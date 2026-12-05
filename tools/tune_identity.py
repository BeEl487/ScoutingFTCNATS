"""Offline tuning of track.seg_identity against the user's mouse labels (seconds per setting).
Needs data/matches/<m>_full/slot_tracks_raw.parquet + plate_reads.parquet (written by track.slots).
python -m tools.tune_identity"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.eval_tracking import labels, pass_metrics, summary
from track import seg_identity

FPS = 30.0


def load(m):
    run = Path(f"data/matches/{m}_full")
    tr = pd.read_parquet(run / "slot_tracks_raw.parquet")
    reads = pd.read_parquet(run / "plate_reads.parquet")
    meta = json.load(open(run / "match_meta.json"))
    alliance = {t: al for al, ts in meta["teams"].items() for t in ts}
    start = max(0.0, meta.get("match_start_in_clip_s", 5.0) - 0.5)
    app = None
    if (run / "appearance.npy").exists():
        app = (pd.read_parquet(run / "appearance_index.parquet"), np.load(run / "appearance.npy"))
    return tr, reads, alliance, int(round(start * FPS)), app


def evaluate(p, data, labs):
    rows, cache = [], {}
    for name, m, team, lab in labs:
        if m not in cache:
            tr, reads, alliance, k0, app = data[m]
            t = seg_identity.identify(tr, reads, alliance, FPS, p, app=app)
            cache[m] = t.assign(k=t.frame + k0, img_x=t.x, img_y=t.y, state=np.where(t.seen, "seen", "est"))
        rows.append(dict(pass_=name, **pass_metrics(lab, cache[m], team)))
    return pd.DataFrame(rows)


def main():
    labs = list(labels())
    data = {m: load(m) for m in {l[1] for l in labs} if Path(f"data/matches/{m}_full/plate_reads.parquet").exists()}
    labs = [l for l in labs if l[1] in data]
    base = dict(seg_identity.P)
    df = evaluate(base, data, labs)
    print("default", summary(df)); print(df[["pass_", "id_acc", "within80"]].to_string(index=False))
    grid = dict(plate_norm=[0, 1], w_col=[0.0, 0.5, 1.0], plate_cap=[2.0, 4.0, 8.0, 16.0], w_keep=[2.0, 4.0, 8.0, 12.0],
                w_prox=[0.0, 3.0, 6.0], close_px=[80, 120, 160], gap_break_s=[1.0, 1.5, 3.0])
    best = (np.average(df.id_acc, weights=df.frames), base)
    for rnd in range(2):   # coordinate descent
        for k, vals in grid.items():
            for v in vals:
                p = dict(best[1], **{k: v})
                if p == best[1]:
                    continue
                d = evaluate(p, data, labs)
                sc = np.average(d.id_acc, weights=d.frames)
                if sc > best[0] + 1e-6:
                    best = (sc, p); print(f"{sc:.3f}", {kk: p[kk] for kk in grid}, summary(d), flush=True)
    print("BEST", round(best[0], 3), best[1])
    Path("data/labels/identity_best.json").write_text(json.dumps(best[1], indent=1))


if __name__ == "__main__":
    main()
