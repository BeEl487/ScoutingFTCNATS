"""Per-match screenshots for checking the data by eye: data/scouting/screenshots/<match>/
  frame_auto.jpg / frame_mid.jpg / frame_end.jpg   broadcast frame + every team's tracked point (seen/estimated)
  auto_paths.png                                   copy of export/auto_paths.png
  shots.png                                        shooting spots on the field (green = make, red = miss, orange = guessed)
python -m reports.screenshots [Q02 Q03 ...]   (default: every *_full run)
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUT = Path("data/scouting/screenshots")
COL = {"red": (60, 60, 255), "blue": (255, 150, 40)}


def frame_at(video, t):
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    return img if ok else None


def annotate(img, tr, k):
    rows = tr[tr.k == k]
    for _, r in rows.iterrows():
        c = COL.get(r.alliance, (200, 200, 200))
        p = (int(r.img_x), int(r.img_y))
        est = r.state in ("estimated", "corrected")
        cv2.circle(img, p, 16, c, 2 if est else -1)
        cv2.putText(img, f"{r.team}{' ?' if est else ''}", (p[0] + 18, p[1] - 8), 0, 1.0, (0, 0, 0), 5)
        cv2.putText(img, f"{r.team}{' ?' if est else ''}", (p[0] + 18, p[1] - 8), 0, 1.0, c, 2)
    return img


def shots_png(run, field_img, out):
    p = run / "export" / "shots.csv"
    base = cv2.resize(cv2.imread(str(field_img)), (720, 720)) if Path(field_img).exists() else np.full((720, 720, 3), 40, np.uint8)
    if p.exists():
        s = pd.read_csv(p).dropna(subset=["shooter_x_in", "shooter_y_in"])
        for _, r in s.iterrows():
            x, y = int(r.shooter_x_in / 144 * 720), int(720 - r.shooter_y_in / 144 * 720)
            inferred = str(r.get("inferred", "False")).lower() == "true"
            made = str(r.made).lower() == "true"
            c = (0, 165, 255) if inferred else ((0, 200, 0) if made else (0, 0, 230))
            cv2.circle(base, (x, y), 7, c, -1); cv2.circle(base, (x, y), 7, (0, 0, 0), 1)
            cv2.putText(base, str(r.team)[-3:], (x + 8, y + 4), 0, 0.4, (255, 255, 255), 1)
    cv2.putText(base, f"{run.name[:-5]} shots: green make, red miss, orange guessed", (8, 22), 0, 0.6, (255, 255, 255), 2)
    cv2.imwrite(str(out), base)


def match(mid):
    run = Path(f"data/matches/{mid}_full")
    tp = run / "export" / "robot_track.csv"
    if not tp.exists():
        return False
    meta = json.load(open(run / "match_meta.json"))
    tr = pd.read_csv(tp)
    tr["k"] = (tr.clip_t * 30).round().astype(int)
    d = OUT / mid; d.mkdir(parents=True, exist_ok=True)
    ms = meta.get("match_start_in_clip_s", 6.0)
    for name, mt in (("auto", 2.0), ("mid", 90.0), ("end", 150.0)):
        t = ms + mt
        img = frame_at(f"videos/matches/{mid}.mp4", t)
        if img is None:
            continue
        img = annotate(img, tr, int(round(t * 30)))
        cv2.putText(img, f"{mid}  match t={mt:.0f}s  (filled = seen, ring + ? = estimated)", (20, 1060), 0, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(d / f"frame_{name}.jpg"), cv2.resize(img, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    if (run / "export" / "auto_paths.png").exists():
        shutil.copy(run / "export" / "auto_paths.png", d / "auto_paths.png")
    shots_png(run, "assets/biobuzz_field.png", d / "shots.png")
    return True


if __name__ == "__main__":
    ids = sys.argv[1:] or sorted(p.name[:-5] for p in Path("data/matches").glob("*_full"))
    for m in ids:
        print(m, "ok" if match(m) else "no export", flush=True)
