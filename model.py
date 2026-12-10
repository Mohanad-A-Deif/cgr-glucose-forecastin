"""Complexity-gated reversion (CGR) forecaster: feature construction for all evaluated variants and the ridge solver."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import solve
EPS = 1e-8


def complexity(x, w):
    """x:(N,w') trailing window -> ordinal-pattern entropy and variogram fractal dimension (both in [0,1]) of the last w points"""
    v = x[:, -w:]
    a, b, c = v[:, :-2], v[:, 1:-1], v[:, 2:]
    code = (a < b) * 4 + (b < c) * 2 + (a < c); H = 0.0
    for k in range(8):
        p = (code == k).mean(1); H = H - np.where(p > 0, p * np.log(np.maximum(p, EPS)), 0.0)
    v1 = ((v[:, 1:] - v[:, :-1]) ** 2).mean(1); v2 = ((v[:, 2:] - v[:, :-2]) ** 2).mean(1)
    fd = np.where(v1 < EPS, 0.0, 1.0 - np.clip(0.5 * np.log2((v2 + EPS) / (v1 + EPS)), 0, 1))
    return np.clip(H / np.log(6.0), 0, 1), fd


def features(X, mu, sd, L=24, blocks=("lags",), ws=(12, 48), zones=(70.0, 180.0)):
    """X:(N,M) raw glucose history in mg/dL (M >= L). Returns feature matrix (bias appended) and the anchor (last value, z units)."""
    Z = (X - mu) / sd; last = Z[:, -1:]; N = len(Z)
    lag = Z[:, -L:] - last                                   # instance-normalised lags
    d = np.diff(Z, axis=1)
    out = [lag]
    base = Z.mean(1, keepdims=True)                          # personal baseline over the whole history (12-16 h)
    if "level" in blocks:
        out += [last, base, Z[:, -12:].mean(1, keepdims=True), Z[:, -48:].mean(1, keepdims=True)]
    rec = np.c_[d[:, -3:], last - base, last]                # short-term dynamics that the regimes modulate
    def gate(g):
        g = (g - g.mean(0)) / (g.std(0) + EPS) if False else g
        return np.concatenate([rec * g[:, j:j + 1] for j in range(g.shape[1])] + [g], 1)
    if "vol" in blocks:
        vol = np.c_[np.log((d[:, -6:] ** 2).mean(1) + 1e-4), np.log((d[:, -24:] ** 2).mean(1) + 1e-4), np.log(Z[:, -48:].var(1) + 1e-4)]
        out.append(gate(vol))
    if any(b in blocks for b in ("cmplx", "ent", "frac", "cmplx_add")):
        pe, fd = zip(*[complexity(Z, w) for w in ws])
        if "cmplx" in blocks:
            out.append(gate(np.stack([v for p in zip(pe, fd) for v in p], 1)))
        if "ent" in blocks:
            out.append(gate(np.stack(pe, 1)))
        if "frac" in blocks:
            out.append(gate(np.stack(fd, 1)))
        if "cmplx_add" in blocks:                            # descriptors as plain additive inputs (no gating)
            out.append(np.stack(pe + fd, 1))
    if "diff0" in blocks or "diffb" in blocks:               # evaluated alternative: multi-scale graph heat diffusion
        from diffusion import descriptors, diffuse
        x3 = lag[:, :, None].astype(np.float32)
        Zd = diffuse(x3, descriptors(x3, 12), 0.02, 1.0, 5.0 if "diffb" in blocks else 0.0, (1.0, 3.0, 8.0))
        out.append(Zd[:, :, :, 0].reshape(N, -1).astype(np.float64))
    if "placebo" in blocks:                                  # control: gates carrying no information
        out.append(gate(np.random.default_rng(len(Z)).random((N, 2 * len(ws)))))
    if "zone" in blocks:                                     # glycaemic-zone hinges (hypo / hyper), in z units
        lo, hi = (zones[0] - mu) / sd, (zones[1] - mu) / sd
        zf = np.c_[np.maximum(lo - last, 0), np.maximum(last - hi, 0), np.abs(last - base), (last - base) ** 2]
        out.append(gate(zf))
    out.append(np.ones((N, 1)))
    return np.concatenate(out, 1), last


class Ridge:
    def fit(self, F, T):
        self.A = F.T @ F / len(F); self.B = F.T @ T / len(F); return self
    def solve(self, lam):
        R = lam * np.eye(len(self.A)); R[-1, -1] = 0; self.W = solve(self.A + R + 1e-10 * np.eye(len(self.A)), self.B, assume_a="pos"); return self
