"""Mouse-follow labelling: hover the mouse over the named robot while the clip plays; its position is the
ground truth used to tune/train the tracker.

Run on Windows (needs window-capable OpenCV): double-click tools\\follow_label.bat
Keys: SPACE pause | , slower | . faster | s skip this pass (not saved) | q quit
Every finished pass is saved immediately to data/labels/follow/<match>_<team>_<clipstart>.csv
(frame index in clip, clip time, mouse x/y in full-res 1920x1080 px, mouse_in_window flag).
Passes cycle through matches on both cameras and through each robot (red1, red2, blue1, blue2).
"""
import csv
import json
import random
import time
from pathlib import Path

import cv2

MATCHES = ["Q02", "Q03", "Q04", "Q05", "Q06", "Q07", "Q08", "Q09"]   # camera A and B alternate
PASS_S = 20.0
W, H = 1280, 720
OUT = Path("data/labels/follow")


def passes():
    rng = random.Random(7)
    plan = []
    for m in MATCHES:
        p = Path(f"data/matches/{m}/match_meta.json")
        if not p.exists():
            continue
        meta = json.load(open(p))
        teams = [(al, t) for al in ("red", "blue") for t in meta.get("teams", {}).get(al, [])]
        if not teams:
            continue
        ms = meta.get("match_start_in_clip_s", 6.0)
        for al, t in teams:
            # one pass in auto, one in the middle of teleop, one near the end
            for off in (0.0, 70.0 + rng.uniform(0, 20), 125.0 + rng.uniform(0, 10)):
                plan.append((m, al, t, ms + off))
    rng.shuffle(plan)
    done = {p.stem for p in OUT.glob("*.csv")}
    return [p for p in plan if f"{p[0]}_{p[2]}_{p[3]:.0f}" not in done]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mouse = {"x": -1, "y": -1}

    def on_mouse(ev, x, y, flags, _):
        mouse["x"], mouse["y"] = x, y

    cv2.namedWindow("follow", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("follow", on_mouse)
    speed = 0.6
    plan = passes()
    print(f"{len(plan)} passes queued. Saved so far: {len(list(OUT.glob('*.csv')))}")
    for k, (m, al, team, t0) in enumerate(plan):
        cap = cv2.VideoCapture(f"videos/matches/{m}.mp4")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
        f0 = int(round(t0 * fps))
        col = (60, 60, 255) if al == "red" else (255, 150, 40)
        ok, img = cap.read()
        if not ok:
            continue
        # get-ready screen: first frame, wait for SPACE
        while True:
            s = cv2.resize(img, (W, H))
            cv2.rectangle(s, (0, 0), (W, 70), (0, 0, 0), -1)
            cv2.putText(s, f"[{k + 1}/{len(plan)}] {m}: follow {al.upper()} {team}  -  put the mouse on it, press SPACE to start",
                        (12, 45), 0, 0.9, col, 2)
            cv2.imshow("follow", s)
            key = cv2.waitKey(30) & 0xFF
            if key == ord(" "):
                break
            if key == ord("q"):
                return
        rows, n, paused, skip = [], int(PASS_S * fps), False, False
        i = 0
        t_last = time.time()
        while i < n:
            if not paused:
                if i > 0:
                    ok, img = cap.read()
                    if not ok:
                        break
                sx, sy = img.shape[1] / W, img.shape[0] / H
                inside = 0 <= mouse["x"] < W and 0 <= mouse["y"] < H
                rows.append([m, team, al, f0 + i, round(t0 + i / fps, 3),
                             round(mouse["x"] * sx, 1), round(mouse["y"] * sy, 1), int(inside)])
                i += 1
            s = cv2.resize(img, (W, H))
            cv2.rectangle(s, (0, 0), (W, 44), (0, 0, 0), -1)
            cv2.putText(s, f"{m} follow {al.upper()} {team}   {i / fps:4.1f}/{PASS_S:.0f}s  speed {speed:.1f}x"
                           f"{'  PAUSED' if paused else ''}   (space pause , slower . faster s skip q quit)",
                        (10, 30), 0, 0.7, col, 2)
            cv2.circle(s, (mouse["x"], mouse["y"]), 14, col, 2)
            cv2.imshow("follow", s)
            wait = max(1, int(1000 / (fps * speed) - (time.time() - t_last) * 1000))
            key = cv2.waitKey(wait) & 0xFF
            t_last = time.time()
            if key == ord(" "):
                paused = not paused
            elif key == ord(","):
                speed = max(0.2, speed - 0.1)
            elif key == ord("."):
                speed = min(1.5, speed + 0.1)
            elif key == ord("s"):
                skip = True; break
            elif key == ord("q"):
                return
        if not skip and len(rows) > fps * 3:
            p = OUT / f"{m}_{team}_{t0:.0f}.csv"
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["match", "team", "alliance", "clip_frame", "clip_t", "x", "y", "in_window"])
                w.writerows(rows)
            print("saved", p)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
