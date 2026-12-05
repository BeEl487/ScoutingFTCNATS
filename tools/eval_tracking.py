"""Score the robot tracker against the user's mouse-follow ground truth (data/labels/follow/*.csv).

python -m tools.eval_tracking [--runs-suffix _full] [--csv out.csv]
Per pass: frames compared, coverage (track has a position), median px error of the labelled team's track,
% within 80 px, identity accuracy (the track nearest the mouse carries the labelled team), and the median
vertical offset (mouse is usually on the robot body, the track point is the ground point).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LBL = Path("data/labels/follow")


def pass_metrics(lab, tr, team, lag_s=0.15):
    """lab: one mouse pass (clip_t, x, y). tr: track rows with k (clip frame @30), team, img_x, img_y[, state]."""
    lab = lab.assign(k=((lab.clip_t - lag_s) * 30).round().astype(int))
    mine = tr[tr.team == team].drop_duplicates("k").set_index("k")
    j = lab.join(mine[["img_x", "img_y"] + (["state"] if "state" in mine else [])], on="k", how="left")
    jj = j.dropna(subset=["img_x"])
    dy = float(np.median(jj.y - jj.img_y)) if len(jj) else 0.0
    dy = float(np.clip(dy, -120, 60))   # mouse sits on the body, track point near the ground
    err = np.hypot(jj.x - jj.img_x, (jj.y - dy) - jj.img_y) if len(jj) else pd.Series(dtype=float)
    g = {k: v for k, v in tr.groupby("k")}
    idok = []
    for k, x, y in zip(lab.k, lab.x, lab.y):
        c = g.get(k)
        if c is not None and len(c):
            d = np.hypot(c.img_x.to_numpy() - x, c.img_y.to_numpy() - (y - dy))
            idok.append(int(c.team.iloc[int(np.argmin(d))] == team))
    return dict(frames=len(lab), coverage=round(float(j.img_x.notna().mean()), 3),
                med_err_px=round(float(np.median(err)), 1) if len(err) else None,
                within80=round(float((err < 80).mean()) * len(jj) / max(1, len(lab)), 3) if len(err) else 0.0,
                id_acc=round(float(np.mean(idok)), 3) if idok else 0.0,
                seen_frac=round(float((jj.state == "seen").mean()), 3) if len(jj) and "state" in jj else None,
                dy_px=round(dy, 1))


def labels():
    for p in sorted(LBL.glob("*.csv")):
        lab = pd.read_csv(p)
        lab = lab[lab.in_window == 1]
        if len(lab):
            yield p.stem, lab.match.iloc[0], int(lab.team.iloc[0]), lab


def score(suffix="_full", runs_root="data/matches"):
    rows = []
    for name, m, team, lab in labels():
        tp = Path(runs_root) / f"{m}{suffix}" / "export" / "robot_track.csv"
        if not tp.exists():
            continue
        tr = pd.read_csv(tp)
        tr = tr[pd.to_numeric(tr.team, errors="coerce").notna()].copy()
        tr["team"] = tr.team.astype(int)
        tr["k"] = (tr.clip_t * 30).round().astype(int)
        rows.append(dict(pass_=name, match=m, team=team, **pass_metrics(lab, tr, team)))
    return pd.DataFrame(rows)


def summary(df):
    w = df.frames
    return (f"within80={np.average(df.within80, weights=w):.3f} id_acc={np.average(df.id_acc, weights=w):.3f} "
            f"coverage={np.average(df.coverage, weights=w):.3f} med_err={df.med_err_px.median():.1f}px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-suffix", default="_full")
    ap.add_argument("--csv")
    a = ap.parse_args()
    df = score(a.runs_suffix)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    if len(df):
        print("OVERALL", summary(df))
    if a.csv:
        df.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
