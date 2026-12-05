"""Field <-> image geometry. Homography H_f2i maps field inches to image pixels."""
from __future__ import annotations

import numpy as np


def homography(field_pts, img_pts) -> np.ndarray:
    """3x3 H mapping field_pts -> img_pts (>=4 correspondences, least-squares/RANSAC if more)."""
    import cv2
    f = np.asarray(field_pts, dtype=np.float64).reshape(-1, 2)
    i = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    if len(f) < 4 or len(f) != len(i):
        raise ValueError("need >=4 matching point pairs")
    if len(f) == 4:
        H = cv2.getPerspectiveTransform(f.astype(np.float32), i.astype(np.float32))
    else:
        H, _ = cv2.findHomography(f, i, 0)
    if H is None:
        raise ValueError("homography estimation failed")
    return np.asarray(H, dtype=np.float64) / H[2, 2]


def project(H, pts) -> np.ndarray:
    """Apply 3x3 H to Nx2 points -> Nx2."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    ph = np.hstack([p, np.ones((len(p), 1))]) @ np.asarray(H, dtype=np.float64).T
    w = ph[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return ph[:, :2] / w


def local_ppi(H, x: float, y: float) -> float:
    """Pixels per inch at field point (x,y), measured along +x."""
    a, b = project(H, [[x, y], [x + 1.0, y]])
    return float(np.hypot(*(b - a)))


def field_polygon_in_image(H, field_w: float = 144.0, field_h: float = 144.0) -> np.ndarray:
    """4x2 image-space corners (0,0),(w,0),(w,h),(0,h)."""
    return project(H, [[0, 0], [field_w, 0], [field_w, field_h], [0, field_h]])
