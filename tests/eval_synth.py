"""Compare a pipeline output dir against synthetic ground truth.

  .venv/Scripts/python -m tests.eval_synth OUT_DIR [--gt data/synth/test]
Writes OUT_DIR/eval.md and OUT_DIR/eval.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

TOL_S = 0.5
POS_MATCH_IN = 30.0
BALL_PX = 15.0


def _rd(p):
    p = Path(p)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _cut_mask(frames_idx, cut):
    m = np.zeros(len(frames_idx), bool)
    for f0, f1 in cut:
        m |= (frames_idx >= f0) & (frames_idx <= f1)
    return m


def eval_robots(pos, gt, gt_cut):
    res = {"per_team": {}}
    if len(pos) == 0:
        return {"per_team": {}, "identity_acc": 0.0, "identity_acc_plate_hidden": 0.0}
    gt = gt[~gt["frame"].isin(gt_cut)]
    posf = {int(f): g for f, g in pos.groupby("frame")}
    errs, correct, nomatch = [], [], 0
    for f, g in gt.groupby("frame"):
        p = posf.get(int(f))
        for _, r in g.iterrows():
            same = None if p is None else p[p["team"] == r["team"]]
            err = np.nan
            if same is not None and len(same):
                err = float(np.hypot(same["fx"].iloc[0] - r["x"], same["fy"].iloc[0] - r["y"]))
            # identity: nearest pipeline robot of same alliance
            ok = np.nan
            if p is not None:
                q = p[p["alliance"] == r["alliance"]]
                if len(q):
                    d = np.hypot(q["fx"] - r["x"], q["fy"] - r["y"]).to_numpy()
                    j = int(d.argmin())
                    ok = float(d[j] < POS_MATCH_IN and q["team"].iloc[j] == r["team"]) if d[j] < POS_MATCH_IN else 0.0
            else:
                ok = 0.0
            errs.append((int(r["team"]), err))
            correct.append((int(r["team"]), ok, bool(r.get("plate_visible", True))))
    e = pd.DataFrame(errs, columns=["team", "err"])
    c = pd.DataFrame(correct, columns=["team", "ok", "plate"])
    for t, g in e.groupby("team"):
        v = g["err"].dropna()
        res["per_team"][int(t)] = {"n": int(len(g)), "found_frac": float(len(v) / max(len(g), 1)),
                                    "mean_err_in": float(v.mean()) if len(v) else None,
                                    "median_err_in": float(v.median()) if len(v) else None,
                                    "p90_err_in": float(v.quantile(.9)) if len(v) else None}
    res["identity_acc"] = float(c["ok"].mean()) if len(c) else 0.0
    h = c[~c["plate"]]
    res["identity_acc_plate_hidden"] = float(h["ok"].mean()) if len(h) else None
    res["identity_acc_per_team"] = {int(t): float(g["ok"].mean()) for t, g in c.groupby("team")}
    return res


def eval_balls(bd, gtb, gt_cut):
    gtb = gtb[(gtb["state"].isin(["ground", "air"])) & ~gtb["frame"].isin(gt_cut)]
    bdf = {int(f): g for f, g in bd.groupby("frame")} if len(bd) else {}
    tp = fn = fp = 0
    frames = set(gtb["frame"].unique()) | set(bdf)
    gg = {int(f): g for f, g in gtb.groupby("frame")}
    for f in frames:
        if f in gt_cut:
            continue
        g, d = gg.get(f), bdf.get(f)
        ng = 0 if g is None else len(g)
        nd = 0 if d is None else len(d)
        if ng and nd:
            D = cdist(g[["px", "py"]].to_numpy(float),
                      np.c_[(d["x1"] + d["x2"]) / 2, (d["y1"] + d["y2"]) / 2])
            r, c = linear_sum_assignment(D)
            m = int((D[r, c] < BALL_PX).sum())
        else:
            m = 0
        tp += m; fn += ng - m; fp += nd - m
    return {"tp": tp, "fn": fn, "fp": fp, "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)}


def match_events(ev, gte, fps):
    out = {}
    for ty in ["intake", "shot", "make", "miss"]:
        g = gte[gte["type"] == ty].sort_values("t")
        p = ev[ev["type"] == ty].sort_values("t") if len(ev) else ev
        used, tp, dts = set(), 0, []
        for _, r in g.iterrows():
            best, bd = None, TOL_S + 1e-9
            for i, q in (p.iterrows() if len(p) else []):
                if i in used or int(q["team"]) != int(r["team"]):
                    continue
                d = abs(q["t"] - r["t"])
                if d <= bd:
                    best, bd = i, d
            if best is not None:
                used.add(best); tp += 1; dts.append(bd)
        out[ty] = {"gt": int(len(g)), "pred": int(len(p)), "tp": tp,
                   "precision": tp / max(len(p), 1) if len(p) else None,
                   "recall": tp / max(len(g), 1) if len(g) else None,
                   "mean_abs_dt_s": float(np.mean(dts)) if dts else None}
    return out


def _cycle(ev, ty="intake"):
    r = {}
    for t, g in ev[ev["type"] == ty].groupby("team"):
        d = np.diff(np.sort(g["t"].to_numpy()))
        if len(d):
            r[int(t)] = float(np.median(d))
    return r


def evaluate(out_dir, gt_dir="data/synth/test"):
    out_dir, gt_dir = Path(out_dir), Path(gt_dir)
    meta = json.load(open(gt_dir / "gt_meta.json"))
    fps = float(meta["fps"])
    cut = meta.get("cut_intervals", [])
    gt_cut = set()
    for f0, f1 in cut:
        gt_cut.update(range(int(f0), int(f1) + 1))
    gtr = pd.read_csv(gt_dir / "gt_robots.csv")
    gtb = pd.read_csv(gt_dir / "gt_balls.csv")
    gte = pd.read_csv(gt_dir / "gt_events.csv")
    if "t" not in gte:
        gte["t"] = gte["frame"] / fps
    pos, bd, ev, fr = (_rd(out_dir / f"{n}.parquet") for n in
                       ["robot_positions", "ball_dets", "events", "frames"])
    R = {"robots": eval_robots(pos, gtr, gt_cut), "balls": eval_balls(bd, gtb, gt_cut)}
    R["events"] = match_events(ev, gte, fps) if len(ev) else match_events(pd.DataFrame(columns=["type", "team", "t"]), gte, fps)
    gc, pc = _cycle(gte), _cycle(ev) if len(ev) else {}
    R["cycle_time"] = {str(t): {"gt_s": gc[t], "pred_s": pc.get(t),
                                "abs_err_s": abs(gc[t] - pc[t]) if t in pc else None} for t in gc}
    if "value" in gte.columns and len(ev):
        sd = {}
        for t, g in gte[gte["type"] == "shot"].groupby("team"):
            p = ev[(ev["type"] == "shot") & (ev["team"] == t)]
            if len(p) and g["value"].notna().any():
                sd[int(t)] = abs(float(g["value"].median()) - float(p["value"].median()))
        R["shot_duration_abs_err_s"] = sd
    if len(fr):
        f = fr["frame"].to_numpy(); wide = fr["is_wide"].astype(bool).to_numpy()
        cm = _cut_mask(f, cut)
        R["coverage"] = {"cut_frames": int(cm.sum()),
                         "cut_flagged_nonwide": float((~wide[cm]).mean()) if cm.any() else None,
                         "noncut_flagged_wide": float(wide[~cm].mean()) if (~cm).any() else None}
    json.dump(R, open(out_dir / "eval.json", "w"), indent=1)
    (out_dir / "eval.md").write_text(_md(R), encoding="utf-8")
    return R


def _f(v):
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def _md(R):
    L = ["# Synthetic evaluation\n", "## Robots\n",
         f"- identity accuracy: {_f(R['robots'].get('identity_acc'))}",
         f"- identity accuracy (plate hidden): {_f(R['robots'].get('identity_acc_plate_hidden'))}\n",
         "| team | n | found | mean err in | median | p90 |", "|---|---|---|---|---|---|"]
    for t, v in R["robots"]["per_team"].items():
        L.append(f"| {t} | {v['n']} | {_f(v['found_frac'])} | {_f(v['mean_err_in'])} | {_f(v['median_err_in'])} | {_f(v['p90_err_in'])} |")
    b = R["balls"]
    L += ["", "## Balls", f"- recall {_f(b['recall'])}, precision {_f(b['precision'])} (tp {b['tp']}, fn {b['fn']}, fp {b['fp']})",
          "", f"## Events (±{TOL_S}s)", "| type | gt | pred | tp | precision | recall | mean |dt| s |", "|---|---|---|---|---|---|---|"]
    for t, v in R["events"].items():
        L.append(f"| {t} | {v['gt']} | {v['pred']} | {v['tp']} | {_f(v['precision'])} | {_f(v['recall'])} | {_f(v['mean_abs_dt_s'])} |")
    L += ["", "## Cycle time (median intake-to-intake)", "| team | gt s | pred s | abs err s |", "|---|---|---|---|"]
    for t, v in R["cycle_time"].items():
        L.append(f"| {t} | {_f(v['gt_s'])} | {_f(v['pred_s'])} | {_f(v['abs_err_s'])} |")
    if "shot_duration_abs_err_s" in R:
        L += ["", "Shot duration abs error (s): " + json.dumps(R["shot_duration_abs_err_s"])]
    if "coverage" in R:
        c = R["coverage"]
        L += ["", "## Coverage vs cut intervals",
              f"- cut frames {c['cut_frames']}; flagged non-wide {_f(c['cut_flagged_nonwide'])}; "
              f"non-cut frames flagged wide {_f(c['noncut_flagged_wide'])}"]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("--gt", default="data/synth/test")
    a = ap.parse_args(argv)
    R = evaluate(a.out_dir, a.gt)
    print((Path(a.out_dir) / "eval.md").read_text())
    return R


if __name__ == "__main__":
    main()
