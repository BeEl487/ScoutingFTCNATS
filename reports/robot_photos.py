"""Pick one clear photo of every team's robot from the match videos.

Stage 1  `python -m reports.robot_photos scan [--step 30] [--matches Q02,Q03]`
    OCR every `step`-th frame of videos/matches/*.mp4 (full frame, digits only) and store every read that
    equals a known team number, with its box, in data/scouting/robot_photos/_reads.csv. Independent of the
    tracker, so the digits on the plate are the evidence (plate_confirmed=True).
Stage 2  `python -m reports.robot_photos select`
    For each team score candidates (plate OCR conf, plate size, robot isolated from other plate reads and
    from robot_dets boxes, fully in frame, outside overlay band, sharpness), crop, upscale, write
    <team>.jpg, index.csv, _contact.jpg. Teams without a plate read are left missing (never invented).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "scouting" / "robot_photos"
VID = ROOT / "videos" / "matches"


def known_teams() -> list[int]:
    d = pd.read_csv(ROOT / "data" / "scouting" / "team_names.csv")
    return sorted(int(t) for t in d.team)


def scan(step: int, matches: list[str] | None):
    import easyocr
    OUT.mkdir(parents=True, exist_ok=True)
    teams = set(known_teams())
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    f = OUT / "_reads.csv"
    new = not f.exists()
    marker = OUT / "_scanned.txt"
    scanned = set(marker.read_text().split()) if marker.exists() else set()
    with open(f, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["match", "vframe", "clip_t", "team", "conf", "x1", "y1", "x2", "y2", "text"])
        for mp in sorted(VID.glob("Q*.mp4")):
            m = mp.stem
            if (matches and m not in matches) or m in scanned:
                continue
            cap = cv2.VideoCapture(str(mp))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for i in range(0, n, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, img = cap.read()
                if not ok:
                    break
                for box, text, conf in reader.readtext(img, allowlist="0123456789"):
                    for mt in re.finditer(r"\d{5}", text):
                        if int(mt.group()) in teams:
                            xs = [p[0] for p in box]
                            ys = [p[1] for p in box]
                            w.writerow([m, i, round(i / fps, 3), int(mt.group()), round(float(conf), 3),
                                        int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), text])
                fh.flush()
            with open(marker, "a") as mk:
                mk.write(m + "\n")
            print("scanned", m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("scan")
    a.add_argument("--step", type=int, default=30)
    a.add_argument("--matches", default="")
    sp.add_parser("select")
    args = ap.parse_args()
    if args.cmd == "scan":
        scan(args.step, [x for x in args.matches.split(",") if x] or None)
    else:
        from reports.robot_photos_select import select
        select()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
