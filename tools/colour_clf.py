"""Learn red/blue alliance from robot colour fingerprints (track.slots.appearance), labelled by plate reads.
The bootstrap detector's HSV rule calls ~95% of blue robots red, so this replaces its colour votes.
python -m tools.colour_clf  -> prints held-out accuracy per match, writes models/alliance_colour.npy"""
import json
from pathlib import Path
import numpy as np, pandas as pd


def samples(m):
    run = Path(f"data/matches/{m}_full")
    if not (run / "appearance.npy").exists() or not (run / "plate_reads.parquet").exists():
        return None
    idx = pd.read_parquet(run / "appearance_index.parquet"); H = np.load(run / "appearance.npy")
    rd = pd.read_parquet(run / "plate_reads.parquet")
    al = {t: a for a, ts in json.load(open(run / "match_meta.json"))["teams"].items() for t in ts}
    lab = rd.groupby(["frame", "slot"]).team.agg(lambda s: s.mode()[0]).to_dict()
    X, y = [], []
    for i, (f, s) in enumerate(zip(idx.frame, idx.slot)):
        for df in (0, -3, 3):
            t = lab.get((f + df, s))
            if t is not None and t in al:
                X.append(H[i]); y.append(1.0 if al[t] == "blue" else -1.0); break
    return (np.array(X), np.array(y)) if X else None


def fit(X, y, lam=1e-3):
    Xb = np.c_[np.sqrt(X), np.ones(len(X))]
    w = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ y)
    return w


def predict(w, X):
    """>0 = blue, <0 = red."""
    return np.c_[np.sqrt(np.atleast_2d(X)), np.ones(len(np.atleast_2d(X)))] @ w


if __name__ == "__main__":
    data = {m: samples(m) for m in sorted(p.name[:-5] for p in Path("data/matches").glob("*_full"))}
    data = {m: d for m, d in data.items() if d is not None and len(d[1]) > 20}
    for m in data:
        X = np.vstack([d[0] for k, d in data.items() if k != m]); y = np.concatenate([d[1] for k, d in data.items() if k != m])
        w = fit(X, y); Xt, yt = data[m]
        print(m, "held-out acc %.2f n=%d blue=%.2f" % ((np.sign(predict(w, Xt)) == yt).mean(), len(yt), (yt > 0).mean()))
    X = np.vstack([d[0] for d in data.values()]); y = np.concatenate([d[1] for d in data.values()])
    Path("models").mkdir(exist_ok=True); np.save("models/alliance_colour.npy", fit(X, y)); print("saved, n =", len(y))
