"""OpenCV click tool: click the 4 field corners (or more landmarks) on a frame; writes the broadcast yaml.

Usage: python -m calib.calibrate <video> <out_yaml> [--t SECONDS] [--landmarks "0,0;144,0;144,144;0,144"]
Click points in the order given by --landmarks (default: near-left, near-right, far-right, far-left corners).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from common.config import deep_merge, load_yaml

DEFAULT_LM = [[0, 0], [144, 0], [144, 144], [0, 144]]


def grab_frame(video, t=0.0):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("could not read frame")
    return f


def click_points(img, n):
    pts = []
    disp = img.copy()

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append([x, y])
            cv2.circle(disp, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(disp, str(len(pts)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calibrate", cb)
    while len(pts) < n:
        cv2.imshow("calibrate", disp)
        if cv2.waitKey(30) == 27:
            break
    cv2.destroyAllWindows()
    return pts


def write_calibration(yaml_path, field_pts, image_pts, ref_png):
    import yaml
    p = Path(yaml_path)
    cfg = load_yaml(p) if p.exists() else {}
    cfg = deep_merge(cfg, {"calibration": {"field_points": field_pts, "image_points": image_pts,
                                           "reference_frame": str(ref_png)}})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_yaml")
    ap.add_argument("--t", type=float, default=0.0)
    ap.add_argument("--landmarks", default=None)
    a = ap.parse_args(argv)
    lm = DEFAULT_LM if not a.landmarks else [[float(v) for v in s.split(",")] for s in a.landmarks.split(";")]
    img = grab_frame(a.video, a.t)
    ref = Path(a.out_yaml).with_suffix(".reference.png")
    ref.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ref), img)
    pts = click_points(img, len(lm))
    if len(pts) < len(lm):
        raise SystemExit("aborted")
    write_calibration(a.out_yaml, lm, pts, ref)
    print("wrote", a.out_yaml)


if __name__ == "__main__":
    main()
