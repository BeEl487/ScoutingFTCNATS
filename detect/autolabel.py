"""Export YOLO pseudo-labels from a processed match dir + its video.

Usage:
  python -m detect.autolabel data/matches/Q8_pilot videos/clip.mp4 --every 15 --min-conf 0.5
Writes data/real_labels/<match>/{images,labels}/ + meta.json (split = train|val, by match).
Classes: 0 robot_red, 1 robot_blue, 2 ball. `frame` is the index within the processed clip,
so pass the same clip the match was run on (use --start-frame if the video has an offset).
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import pandas as pd

CLASSES = ["robot_red", "robot_blue", "ball"]


def auto_split(match, val_frac=0.2):
    """Deterministic per-match split so a match never lands in both sets."""
    h = int(hashlib.md5(match.encode()).hexdigest(), 16) % 1000
    return "val" if h < val_frac * 1000 else "train"


def yolo_line(cls, x1, y1, x2, y2, w, h):
    x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def collect_labels(match_dir, min_conf_robot=0.5, min_conf_ball=0.5):
    """-> dict frame -> list[(cls, x1, y1, x2, y2)] from the parquet tables."""
    match_dir = Path(match_dir)
    out = {}
    rp, bp = match_dir / "robot_dets.parquet", match_dir / "ball_dets.parquet"
    if rp.exists():
        r = pd.read_parquet(rp)
        r = r[r.conf >= min_conf_robot]
        for row in r.itertuples():
            cls = 0 if row.alliance == "red" else 1
            out.setdefault(int(row.frame), []).append((cls, row.x1, row.y1, row.x2, row.y2))
    if bp.exists():
        b = pd.read_parquet(bp)
        b = b[b.conf >= min_conf_ball]
        for row in b.itertuples():
            out.setdefault(int(row.frame), []).append((2, row.x1, row.y1, row.x2, row.y2))
    return out


def export(match_dir, video, out_root="data/real_labels", every=15, min_conf=0.5,
           min_conf_ball=None, split=None, val_frac=0.2, start_frame=0, max_images=None,
           jpg_quality=92):
    match_dir = Path(match_dir)
    match = match_dir.name
    split = split or auto_split(match, val_frac)
    labels = collect_labels(match_dir, min_conf, min_conf if min_conf_ball is None else min_conf_ball)
    out = Path(out_root) / match
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"cannot open video {video}")
    n_img = n_box = 0
    idx = 0
    while True:
        if not cap.grab():
            break
        f = idx - start_frame
        idx += 1
        if f < 0 or f % every != 0 or f not in labels:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        h, w = img.shape[:2]
        lines = [l for l in (yolo_line(c, *b, w, h) for c, *b in labels[f]) if l]
        if not lines:
            continue
        name = f"{match}_{f:06d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        n_img += 1
        n_box += len(lines)
        if max_images and n_img >= max_images:
            break
    cap.release()
    meta = dict(match=match, split=split, images=n_img, boxes=n_box, every=every,
                min_conf=min_conf, source_video=str(video), classes=CLASSES, reviewed=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("match_dir")
    ap.add_argument("video")
    ap.add_argument("--out", default="data/real_labels")
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--min-conf-ball", type=float, default=None)
    ap.add_argument("--split", choices=["train", "val"], default=None, help="default: hash of match name")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    print(export(a.match_dir, a.video, a.out, a.every, a.min_conf, a.min_conf_ball, a.split,
                 a.val_frac, a.start_frame, a.max_images))


if __name__ == "__main__":
    main()
