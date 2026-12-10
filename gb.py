"""Re-implementation of the GlucoBench data protocol (interpolation, segmenting, seeded split, back-testing)
without the darts / torch dependency. Logic follows data_formatter/utils.py and lib/linreg.py of the official repo."""
import math, os, pickle, numpy as np, pandas as pd, yaml
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
HERE = Path(__file__).resolve().parent
# Location of a clone of https://github.com/IrinaStatsLab/GlucoBench (override with the GLUCOBENCH_DIR environment variable)
REPO = Path(os.environ.get("GLUCOBENCH_DIR", HERE / "GlucoBench"))
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)


def load(name):
    """-> (cfg, segs) ; segs = list of dict(id, sid, gl) in the benchmark's order."""
    f = CACHE / f"{name}.pkl"
    cfg = yaml.safe_load(open(REPO / "config" / f"{name}.yaml"))
    if f.exists():
        return cfg, pickle.load(open(f, "rb"))
    raw = REPO / "raw_data" / f"{name}.csv"
    if not raw.exists():
        raise FileNotFoundError(f"{raw} not found. Run `python get_data.py` first (see README).")
    df = pd.read_csv(raw, index_col=False if cfg["index_col"] == -1 else cfg["index_col"])
    df = df[["id", "time", "gl"]]
    d = cfg.get("drop")
    if d:
        if d.get("rows"):
            df = df.drop(d["rows"]).reset_index(drop=True)
        if d.get("columns"):
            for c, v in d["columns"].items():
                df = df.loc[~df[c].isin(v)].copy()
    df = df.dropna(subset=["id", "time", "gl"])
    df["time"] = pd.to_datetime(df["time"]); df["gl"] = df["gl"].astype(np.float32)
    df["id"] = LabelEncoder().fit_transform(df["id"].astype("category")).astype(np.float32)
    ip = cfg["interpolation_params"]; freq = cfg["observation_interval"]
    df["time"] = df["time"].dt.round("1min")
    segs = []
    for pid, g in df.groupby("id"):
        g = g.sort_values("time")
        lag = (g["time"].diff().dt.total_seconds().fillna(0) / 60.0).astype(int)
        g = g.assign(seg=(lag > ip["gap_threshold"]).cumsum())
        for _, s in g.groupby("seg"):
            if len(s) < ip["min_drop_length"]:
                continue
            s = s.set_index("time")
            new = pd.date_range(start=s.index[0], end=s.index[-1], freq=freq)
            v = s["gl"].reindex(new.union(s.index)).interpolate(method="index").reindex(new)
            segs.append(dict(id=pid, sid=len(segs), gl=v.values.astype(np.float64)))
    pickle.dump(segs, open(f, "wb"))
    return cfg, segs


def split(cfg, segs, seed):
    """Seeded split identical to utils.split -> dict of lists of arrays: train, val, test (ID), ood"""
    sp = cfg["split_params"]; Ls = sp["length_segment"]; M = cfg["max_length_input"]
    np.random.seed(seed)
    ids = pd.unique(np.array([s["id"] for s in segs]))
    test_ids = set(np.random.choice(ids, math.ceil(len(ids) * sp["test_percent_subjects"]), replace=False))
    out = dict(train=[], val=[], test=[], ood=[]); meta = dict(train=[], val=[], test=[], ood=[])
    def add(k, arr, pid):
        if len(arr):
            out[k].append(arr); meta[k].append(pid)
    by = {}
    for s in segs:
        if s["id"] in test_ids:
            add("ood", s["gl"], s["id"])
        else:
            by.setdefault(s["id"], []).append(s["gl"])
    for pid in sorted(by):
        S = by[pid]
        if len(S) >= 2:
            for a in S[:-2]:
                add("train", a, pid)
            pen, last = S[-2], S[-1]
            if len(last) >= M + 3 * Ls:
                add("train", pen, pid); add("train", last[:-2 * Ls], pid)
                add("val", last[-2 * Ls - M:-Ls], pid); add("test", last[-Ls - M:], pid)
            elif len(last) >= M + 2 * Ls:
                add("train", pen, pid); add("val", last[:-Ls], pid); add("test", last[-Ls - M:], pid)
            else:
                add("test", last, pid)
                if len(pen) >= M + 2 * Ls:
                    add("val", pen[-Ls - M:], pid); add("train", pen[:-Ls], pid)
                else:
                    add("train", pen, pid)
        else:
            a = S[0]
            if len(a) >= M + 3 * Ls:
                add("train", a[:-2 * Ls], pid); add("val", a[-2 * Ls - M:-Ls], pid); add("test", a[-Ls - M:], pid)
            elif len(a) >= M + 2 * Ls:
                add("train", a[:-Ls], pid); add("test", a[-Ls - M:], pid)
            else:
                add("train", a, pid)
    return out, meta


def windows(series, pids, L, H, stride=1, start=None):
    """Sliding windows. start=None: every position (training). start=M: benchmark back-test origins M, M+stride, ..."""
    X, Y, P = [], [], []
    for a, pid in zip(series, pids):
        t0 = L if start is None else start
        for t in range(t0, len(a) - H + 1, stride):
            X.append(a[t - L:t]); Y.append(a[t:t + H]); P.append(pid)
    if not X:
        return np.zeros((0, L)), np.zeros((0, H)), np.zeros(0)
    return np.asarray(X), np.asarray(Y), np.asarray(P)
