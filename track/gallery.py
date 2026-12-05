"""Event-wide appearance gallery: team -> embedding prototypes from confident tracklets."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

DEFAULT_PATH = os.path.join("data", "gallery.npz")


def _norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def _read(path, name):
    for ext in (".parquet",):
        p = os.path.join(path, name + ext)
        if os.path.exists(p):
            return pd.read_parquet(p)
    return None


def match_dirs(root="data/matches"):
    if not os.path.isdir(root):
        return []
    return sorted(os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def tracklet_means(match_dir):
    """tracklet -> (L2-normalised mean embedding, n_embeddings) for one match dir."""
    npy = os.path.join(match_dir, "embeddings.npy")
    idx = _read(match_dir, "embeddings_index")
    if idx is None or not os.path.exists(npy) or not len(idx):
        return {}
    e = np.load(npy).astype(np.float32)
    out = {}
    for tid, rows in idx.groupby("tracklet"):
        if tid < 0:
            continue
        rr = rows["row"].values
        rr = rr[rr < len(e)]
        if len(rr):
            out[int(tid)] = (_norm(e[rr].mean(0)), int(len(rr)))
    return out


def reject_outliers(X, z=2.0, min_sim=0.5, iters=3):
    """Boolean keep-mask over rows of X (n,d, unit norm): drop those far from the robust centroid."""
    n = len(X)
    keep = np.ones(n, bool)
    if n < 3:
        return keep
    for _ in range(iters):
        c = _norm(np.median(X[keep], axis=0))
        s = X @ c
        mu, sd = s[keep].mean(), s[keep].std()
        new = (s >= max(min_sim, mu - z * sd)) if sd > 1e-6 else (s >= min_sim)
        if new.sum() < 2 or (new == keep).all():
            break
        keep = new
    return keep


def reduce_prototypes(X, max_protos, seed=0):
    """Cosine k-means down to <= max_protos unit prototypes (deterministic)."""
    if len(X) <= max_protos:
        return _norm(X)
    rng = np.random.default_rng(seed)
    c = [X[rng.integers(len(X))]]
    for _ in range(max_protos - 1):  # farthest-point init
        d = 1 - (X @ np.array(c).T).max(1)
        c.append(X[int(d.argmax())])
    C = np.array(c)
    for _ in range(10):
        a = (X @ C.T).argmax(1)
        for k in range(len(C)):
            if (a == k).any():
                C[k] = _norm(X[a == k].mean(0))
    return C


def build_gallery(root="data/matches", min_conf=0.8, methods=("manual", "ocr"), max_protos=5,
                  min_dets=3, prior=None, z=2.0):
    """Return dict team -> (k,d) float32 prototypes. Only non-dropped tracklets with identity
    method in `methods` and conf >= min_conf are used (appearance-only labels are excluded to
    avoid self-reinforcement). `prior` (existing gallery) prototypes are merged in as samples."""
    samples = {}
    for md in match_dirs(root):
        ident = _read(md, "identity")
        if ident is None or not len(ident):
            continue
        means = tracklet_means(md)
        ok = ident[(~ident.dropped) & (ident.team >= 0) & (ident.conf >= min_conf) &
                   ident.method.isin(methods)]
        for r in ok.itertuples():
            m = means.get(int(r.tracklet))
            if m is not None and m[1] >= min_dets:
                samples.setdefault(int(r.team), []).append(m[0])
    for t, P in (prior or {}).items():
        for p in np.atleast_2d(P):
            samples.setdefault(int(t), []).append(_norm(np.asarray(p, np.float32)))
    gal = {}
    for t, v in samples.items():
        X = np.array(v, dtype=np.float32)
        X = X[reject_outliers(X, z=z)]
        gal[t] = reduce_prototypes(X, max_protos).astype(np.float32)
    return gal


def save_gallery(gal, path=DEFAULT_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **{f"t{t}": np.asarray(P, np.float32) for t, P in gal.items()})
    return path


def load_gallery(path=DEFAULT_PATH):
    if not os.path.exists(path):
        return {}
    with np.load(path) as z:
        return {int(k[1:]): z[k] for k in z.files if k.startswith("t")}


def update_gallery(root="data/matches", path=DEFAULT_PATH, **kw):
    """Rebuild from all matches, merging the previously saved gallery as a prior."""
    gal = build_gallery(root, prior=load_gallery(path), **kw)
    save_gallery(gal, path)
    return gal


def for_identity(gal):
    """Adapt to resolve_identity's gallery arg (team -> single vector): normalised mean of prototypes."""
    return {int(t): _norm(np.asarray(P, np.float32).mean(0)) for t, P in gal.items() if len(P)}


def reanalyze_all(root, game_cfg, gal, analyze_fn=None, manual_tags=None):
    """Re-run analyze() for every match with the gallery; return (changes_df, summary dict).
    changes_df rows: match, tracklet, old_team, new_team, old_conf, new_conf."""
    if analyze_fn is None:
        from pipeline.analyze import analyze as analyze_fn
    g = for_identity(gal)
    rows, summ = [], {}
    for md in match_dirs(root):
        mp = os.path.join(md, "match_meta.json")
        if not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        mid = meta.get("match_id", os.path.basename(md))
        old = _read(md, "identity")
        res = analyze_fn(md, game_cfg, meta, manual_tags=(manual_tags or {}).get(mid), gallery=g)
        new = res["identity"]
        o = old.set_index("tracklet") if old is not None and len(old) else pd.DataFrame()
        n_ch = 0
        for r in new.itertuples():
            ot, oc = (int(o.team[r.tracklet]), float(o.conf[r.tracklet])) if r.tracklet in o.index else (-2, 0.0)
            if ot != r.team or abs(oc - r.conf) > 0.2:
                rows.append(dict(match=mid, tracklet=int(r.tracklet), old_team=ot, new_team=int(r.team),
                                 old_conf=oc, new_conf=float(r.conf)))
                n_ch += int(ot != r.team)
        summ[mid] = dict(n_tracklets=len(new), team_changes=n_ch)
    cols = ["match", "tracklet", "old_team", "new_team", "old_conf", "new_conf"]
    return pd.DataFrame(rows, columns=cols), summ
