"""Camera -> field mapping and the hand-drawn floor mask, read from a broadcast config.

`calib/field_mask.py` (the click tool) writes these keys into a broadcast yaml:

    calibration:
      image_points: [[x,y] x4]      # near-left, near-right, far-right, far-left (full-res px)
      extra_points: [[px,py,fx,fy]]  # extra clicked landmarks (image px -> field inches)
      H: [[..],[..],[..]]            # 3x3 IMAGE px -> FIELD inches, fitted on corners + extras
    floor_polygon: [[x,y], ...]      # visible floor outline in full-res px

Helpers here:
    load_H(cfg)          -> 3x3 image->field (calibration.H if present, else from image_points/field_points)
    to_field(cfg, pts)   -> Nx2 field inches for Nx2 image px
    in_floor(cfg, x, y)  -> True if (x,y) image px is inside floor_polygon (True when no polygon is set)
    floor_mask(cfg, (h,w)) -> uint8 0/255 mask of the floor polygon
    FieldMap(cfg)        -> same thing with the arrays cached (use this in per-frame loops)

How the lead should wire this in (not done here on purpose):
  * track/slots.py builds `Hm = cv2.getPerspectiveTransform(image_points, field_points)` near the end of
    main(); replace with `Hm = load_H(bc)` (same direction: image -> field) and pass it on unchanged to
    events.shots.find_shots / shooting_sessions.
  * Robot and ball detections: drop a detection when `not fm.in_floor(foot_x, foot_y)` where
    fm = FieldMap(bc) and the foot point is the box bottom-centre (robots) or the ball centre. For a whole
    frame use `floor_mask(bc, frame.shape[:2])` once and index it.
  * Anything that only reads `calibration.image_points` still works: field_mask.py also writes the corners
    re-projected from the fitted H there, so old code gets the refined corners for free.
"""
from __future__ import annotations

import numpy as np

DEFAULT_FIELD_PTS = [[0, 0], [144, 0], [144, 144], [0, 144]]


def load_H(cfg: dict) -> np.ndarray:
    """3x3 homography image px -> field inches."""
    cal = cfg.get("calibration", cfg) or {}
    if cal.get("H") is not None:
        H = np.asarray(cal["H"], dtype=np.float64).reshape(3, 3)
        return H / H[2, 2]
    import cv2
    img = np.float32(cal["image_points"])
    fld = np.float32(cal.get("field_points") or DEFAULT_FIELD_PTS)
    H = cv2.getPerspectiveTransform(img, fld).astype(np.float64)
    return H / H[2, 2]


def _project(H, pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    ph = np.hstack([p, np.ones((len(p), 1))]) @ np.asarray(H, dtype=np.float64).T
    w = ph[:, 2:3]
    return ph[:, :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)


def to_field(cfg: dict, pts) -> np.ndarray:
    return _project(load_H(cfg), pts)


def floor_polygon(cfg: dict):
    poly = cfg.get("floor_polygon")
    if not poly or len(poly) < 3:
        return None
    return np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)


def in_floor(cfg: dict, x: float, y: float) -> bool:
    poly = floor_polygon(cfg)
    if poly is None:
        return True
    import cv2
    return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def floor_mask(cfg: dict, shape) -> np.ndarray:
    import cv2
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    poly = floor_polygon(cfg)
    if poly is None:
        m[:] = 255
    else:
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    return m


class FieldMap:
    """Cached H + polygon for per-frame use."""

    def __init__(self, cfg: dict):
        self.H = load_H(cfg)
        self.poly = floor_polygon(cfg)

    def to_field(self, pts) -> np.ndarray:
        return _project(self.H, pts)

    def in_floor(self, x: float, y: float) -> bool:
        if self.poly is None:
            return True
        import cv2
        return cv2.pointPolygonTest(self.poly, (float(x), float(y)), False) >= 0
