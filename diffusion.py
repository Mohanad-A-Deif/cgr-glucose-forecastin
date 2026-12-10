"""Local complexity descriptors and the multi-scale graph heat-diffusion operator (evaluated alternative)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-8


def descriptors(X, w, chunk=2048):
    """Local complexity field. X:(N,L,C) -> (N,L,C,2) = [ordinal-pattern entropy, variogram fractal dim - 1], both in [0,1]."""
    N, L, C = X.shape; p = w // 2
    out = np.empty((N, L, C, 2), np.float32)
    for i in range(0, N, chunk):
        x = np.moveaxis(X[i:i + chunk], 1, 2).astype(np.float64)
        v = sliding_window_view(np.pad(x, ((0, 0), (0, 0), (p, w - 1 - p)), mode="reflect"), w, axis=-1)
        a, b, c = v[..., :-2], v[..., 1:-1], v[..., 2:]
        code = (a < b) * 4 + (b < c) * 2 + (a < c)
        Hs = 0.0
        for k in range(8):
            pk = (code == k).mean(-1)
            Hs = Hs - np.where(pk > 0, pk * np.log(np.maximum(pk, EPS)), 0.0)
        pe = np.clip(Hs / np.log(6.0), 0, 1)
        v1 = ((v[..., 1:] - v[..., :-1]) ** 2).mean(-1); v2 = ((v[..., 2:] - v[..., :-2]) ** 2).mean(-1)
        hurst = np.clip(0.5 * np.log2((v2 + EPS) / (v1 + EPS)), 0, 1)
        fd = np.where(v1 < EPS, 0.0, 1.0 - hurst)
        out[i:i + chunk] = np.moveaxis(np.stack([pe, fd], -1), 1, 2)
    return out


def kernel(D, tau, alpha, beta, wgt=(1.0, 1.0)):
    """Row-stochastic fracto-entropic transition matrices. D:(n,L,C,2) -> P:(n,C,L,L)"""
    L = D.shape[1]; idx = np.arange(L)
    T = np.exp(-tau * np.abs(idx[:, None] - idx[None, :]).astype(float) ** alpha) if tau > 0 else np.ones((L, L))
    np.fill_diagonal(T, 0.0); T = T.astype(np.float32)
    c = np.moveaxis(D, 1, 2).astype(np.float32)
    if beta > 0 and any(wgt):
        d2 = np.zeros(c.shape[:2] + (L, L), np.float32)
        for k, wk in enumerate(wgt):
            if wk:
                d2 += np.float32(wk) * (c[..., :, None, k] - c[..., None, :, k]) ** 2
        d2 *= np.float32(-beta); np.exp(d2, out=d2); d2 *= T; W = d2
    else:
        W = np.broadcast_to(T, c.shape[:2] + (L, L)).copy()
    W /= (W.sum(-1, keepdims=True) + np.float32(1e-12))
    return W


def diffuse(Xn, D, tau, alpha, beta, scales, wgt=(1.0, 1.0), chunk=1024):
    """Multi-scale heat diffusion exp(-s (I-P)) x via a positive (Poisson-weighted) Taylor series. -> (N, K, L, C)"""
    N, L, C = Xn.shape
    Z = np.empty((N, len(scales), L, C), np.float32)
    for i in range(0, N, chunk):
        P = kernel(D[i:i + chunk], tau, alpha, beta, wgt)
        z = np.moveaxis(Xn[i:i + chunk], 1, 2).astype(np.float32)[..., None]
        prev = 0.0
        for k, s in enumerate(scales):
            ds = s - prev; prev = s
            term = z; acc = z.copy()
            for m in range(1, int(np.ceil(2.5 * ds + 6)) + 1):
                term = (P @ term) * np.float32(ds / m); acc += term
            z = np.float32(np.exp(-ds)) * acc
            Z[i:i + chunk, k] = np.moveaxis(z[..., 0], 1, 2)
    return Z
