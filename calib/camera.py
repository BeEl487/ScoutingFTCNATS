"""Camera model: calibrated homography + per-frame ORB/RANSAC refinement against a reference frame."""
from __future__ import annotations

import cv2
import numpy as np

from common.geometry import field_polygon_in_image, homography


class CameraModel:
    def __init__(self, broadcast_cfg: dict, ref_frame=None, refine_every: int = 5, min_inliers: int = 25,
                 field_w: float = 144.0, field_h: float = 144.0, margin_px: float = 0.0):
        cal = broadcast_cfg["calibration"]
        self.H0 = homography(cal["field_points"], cal["image_points"])
        self.field_w, self.field_h = field_w, field_h
        self.refine_every = max(1, int(refine_every))
        self.min_inliers = min_inliers
        self.margin = margin_px
        if ref_frame is None and cal.get("reference_frame"):
            ref_frame = cv2.imread(str(cal["reference_frame"]))
        elif isinstance(ref_frame, str):
            ref_frame = cv2.imread(ref_frame)
        self.ref = ref_frame
        self.orb = cv2.ORB_create(2000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._kp_r = self._des_r = None
        if self.ref is not None:
            self._kp_r, self._des_r = self.orb.detectAndCompute(cv2.cvtColor(self.ref, cv2.COLOR_BGR2GRAY), None)
        self._last = (None, False, 0)

    def _inside(self, H, w, h) -> bool:
        poly = field_polygon_in_image(H, self.field_w, self.field_h)
        if not np.all(np.isfinite(poly)):
            return False
        m = self.margin
        return bool(np.all((poly[:, 0] >= -m) & (poly[:, 0] <= w + m) & (poly[:, 1] >= -m) & (poly[:, 1] <= h + m)))

    def update(self, frame_idx: int, bgr):
        """-> (H_f2i or None, is_wide, inliers)."""
        try:
            h, w = bgr.shape[:2]
            if self.ref is None or self._des_r is None or len(self._des_r) < 8:
                ok = self._inside(self.H0, w, h)
                self._last = (self.H0 if ok else None, ok, 0)
                return self._last
            if frame_idx % self.refine_every != 0:
                return self._last
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            kp, des = self.orb.detectAndCompute(gray, None)
            if des is None or len(kp) < 8:
                self._last = (None, False, 0)
                return self._last
            matches = self.bf.match(self._des_r, des)
            if len(matches) < 8:
                self._last = (None, False, 0)
                return self._last
            src = np.float32([self._kp_r[m.queryIdx].pt for m in matches])
            dst = np.float32([kp[m.trainIdx].pt for m in matches])
            M, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)   # ref img -> frame
            inl = int(mask.sum()) if mask is not None else 0
            if M is None or inl < self.min_inliers:
                self._last = (None, False, inl)
                return self._last
            H = M @ self.H0
            H = H / H[2, 2]
            ok = self._inside(H, w, h)
            self._last = (H if ok else None, ok, inl)
            return self._last
        except Exception:
            self._last = (None, False, 0)
            return self._last
