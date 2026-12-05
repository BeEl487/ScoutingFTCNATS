"""Read the 4 team numbers and the score-bar layout from a match clip's broadcast overlay.

python -m ingest.read_teams Q05 Q06 [--write] [--force]

Score bar is at the bottom (Q01-Q04, start of Q05) or the top (rest). Team boxes (1920x1080): red x 455-635,
blue x 1285-1465, y 925-1075 (bottom) / y 100-250 (top); each box holds two stacked team numbers.
Layout = which band has the solid red alliance panel (x 20-440). Teams = majority vote over several frames.
--write puts teams into data/matches/<id>/match_meta.json (only if empty unless --force).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

BANDS = {"bottom": (925, 1075), "top": (100, 250)}
MASK = {"bottom": [825, 1080], "top": [0, 270]}
BOX_X = {"red": (455, 635), "blue": (1285, 1465)}
TIMES = (25, 45, 65, 85, 105, 125, 145, 160)   # s after match start
_rd = None


def _frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    if ok and img.shape[1] != 1920:
        img = cv2.resize(img, (1920, 1080))
    return img if ok else None


def frame_layout(img):
    """'top'/'bottom'/None by the red alliance panel left of the team box."""
    sc = {}
    for k, (y1, y2) in BANDS.items():
        p = img[y1:y2, 20:440].astype(int)
        red = (p[..., 2] > 110) & (p[..., 2] - p[..., 1] > 60) & (p[..., 2] - p[..., 0] > 60)
        sc[k] = red.mean()
    k = max(sc, key=sc.get)
    return k if sc[k] > 0.2 else None


def _read_box(img, layout, side):
    global _rd
    if _rd is None:
        import easyocr
        _rd = easyocr.Reader(["en"], gpu=True, verbose=False)
    y1, y2 = BANDS[layout]
    x1, x2 = BOX_X[side]
    box = img[y1:y2, x1 + 40:x2] if side == "red" else img[y1:y2, x1:x2 - 45]   # skip the team logo (red: left, blue: right)
    out = []
    for half in (box[: box.shape[0] // 2], box[box.shape[0] // 2:]):
        g = cv2.resize(cv2.cvtColor(half, cv2.COLOR_BGR2GRAY), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        txt = "".join(t for _, t, c in _rd.readtext(g, allowlist="0123456789") if c > 0.3)
        out.append(int(txt) if 3 <= len(txt) <= 5 else None)
    return out


def read_match(mid, meta=None):
    meta = meta or json.load(open(f"data/matches/{mid}/match_meta.json"))
    s0 = meta.get("match_start_in_clip_s", 5.0)
    cap = cv2.VideoCapture(f"videos/matches/{mid}.mp4")
    layouts, votes = Counter(), {k: Counter() for k in ("red0", "red1", "blue0", "blue1")}
    for t in TIMES:
        img = _frame(cap, s0 + t)
        if img is None:
            continue
        lay = frame_layout(img)
        layouts[lay] += 1
        if lay is None:
            continue
        for side in ("red", "blue"):
            for i, n in enumerate(_read_box(img, lay, side)):
                if n:
                    votes[f"{side}{i}"][n] += 1
    best = {k: (v.most_common(1)[0] if v else (None, 0)) for k, v in votes.items()}
    teams = {s: [best[f"{s}{i}"][0] for i in (0, 1) if best[f"{s}{i}"][0]] for s in ("red", "blue")}
    layout = max((k for k in layouts if k), key=lambda k: layouts[k], default="bottom")
    return {"teams": teams, "layout": layout, "layout_votes": dict(layouts),
            "support": {k: v[1] for k, v in best.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for mid in a.matches:
        p = Path(f"data/matches/{mid}/match_meta.json")
        meta = json.load(open(p))
        r = read_match(mid, meta)
        print(mid, json.dumps(r), flush=True)
        if a.write and (a.force or not any(meta.get("teams", {}).values())):
            meta["teams"] = r["teams"]
            json.dump(meta, open(p, "w"), indent=1)


if __name__ == "__main__":
    main()
