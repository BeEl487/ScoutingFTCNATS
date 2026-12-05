"""Click tool: mark the field floor on a broadcast frame, fit camera->field homography, draw the floor mask.

Usage (Windows, needs a GUI):
    .venv\\Scripts\\python -m calib.field_mask --video videos/matches/Q02.mp4 --t 100 ^
        --config configs/broadcast_aus_nats_s1_main.yaml

Steps (the window shows the frame with a 250 px grey border so you can click off-screen corners):
  A  Click the 4 floor corners: near-left, near-right, far-right, far-left (near = camera side).
     Existing corners from the config are shown dimmed; Enter with no clicks keeps them.
  B  (optional, 'n' skips) Click extra landmarks; after each click type its number (or "fx,fy" inches)
     in the terminal. Fit = cv2.findHomography(method=0) on corners + extras.
  C  Click a polygon around the visible floor. 'f' fills it from the fitted field outline (clipped to frame).
  D  Check: 24-in grid warped onto the frame + top-down 720x720 warp side by side.
     Enter saves, 'b' goes back to step A, Esc quits without saving.
Keys in A-C: left click add, right click or 'u' undo, 'r' reset, Enter accept, Esc quit.

Saves into the config (a .bak copy is kept): calibration.image_points (corners re-projected from the fitted
H), calibration.extra_points [[px,py,fx,fy]], calibration.H (3x3 image->field), floor_polygon [[x,y]].
Comments and the rest of the file are kept (line-level edit; falls back to a full yaml dump if that fails).
See calib/field_map.py for reading it back.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np

FIELD = 144.0
CORNER_FIELD = [[0, 0], [144, 0], [144, 144], [0, 144]]
CORNER_NAMES = ["near-left", "near-right", "far-right", "far-left"]
PAD = 250
DISPLAY_W = 1600
TOP = 720  # top-down image size (px), 5 px per inch


# ---------------------------------------------------------------- landmarks

def landmarks() -> list[tuple[str, tuple[float, float]]]:
    """Known floor points: wall midpoints, then 24-in tile seams along each wall, then field centre."""
    out = [("near wall mid", (72, 0)), ("right wall mid", (144, 72)),
           ("far wall mid", (72, 144)), ("left wall mid", (0, 72))]
    for v in (24, 48, 96, 120):
        out.append((f"near wall seam x={v}", (v, 0)))
    for v in (24, 48, 96, 120):
        out.append((f"far wall seam x={v}", (v, 144)))
    for v in (24, 48, 96, 120):
        out.append((f"left wall seam y={v}", (0, v)))
    for v in (24, 48, 96, 120):
        out.append((f"right wall seam y={v}", (144, v)))
    out.append(("field centre", (72, 72)))
    return [(n, (float(a), float(b))) for n, (a, b) in out]


def parse_landmark(s: str):
    """'3' -> landmark #3 field point; '36,48' -> (36,48). None if not understood."""
    s = s.strip()
    lm = landmarks()
    if re.fullmatch(r"\d+", s):
        i = int(s)
        return lm[i][1] if 0 <= i < len(lm) else None
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*", s)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    return None


# ---------------------------------------------------------------- fitting

def project(H, pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    ph = np.hstack([p, np.ones((len(p), 1))]) @ np.asarray(H, dtype=np.float64).T
    w = ph[:, 2:3]
    return ph[:, :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)


def fit_H(corners_px, extras=()) -> np.ndarray:
    """Image px -> field inches from 4 corners + extras [[px,py,fx,fy]]. Least squares on all points."""
    import cv2
    img = [list(map(float, c)) for c in corners_px]
    fld = [list(map(float, f)) for f in CORNER_FIELD]
    for px, py, fx, fy in extras:
        img.append([float(px), float(py)])
        fld.append([float(fx), float(fy)])
    img = np.asarray(img, np.float64)
    fld = np.asarray(fld, np.float64)
    if len(img) == 4:
        H = cv2.getPerspectiveTransform(img.astype(np.float32), fld.astype(np.float32)).astype(np.float64)
    else:
        H, _ = cv2.findHomography(img, fld, 0)
    if H is None:
        raise ValueError("homography fit failed (points collinear?)")
    return H / H[2, 2]


def refined_corners(H) -> np.ndarray:
    """Field corners projected back into the image with the fitted H (4x2 px)."""
    return project(np.linalg.inv(H), CORNER_FIELD)


def residuals(H, corners_px, extras=()) -> list[tuple[str, float]]:
    """Per-point error in field inches."""
    out = []
    for name, c, f in zip(CORNER_NAMES, corners_px, CORNER_FIELD):
        out.append((name, float(np.hypot(*(project(H, [c])[0] - f)))))
    for px, py, fx, fy in extras:
        out.append((f"({fx:g},{fy:g})", float(np.hypot(*(project(H, [[px, py]])[0] - [fx, fy])))))
    return out


def topdown_matrix(H) -> np.ndarray:
    """Image px -> top-down px (720x720, near wall at the bottom)."""
    s = TOP / FIELD
    S = np.array([[s, 0, 0], [0, -s, TOP], [0, 0, 1]], np.float64)
    return S @ H


def field_outline_polygon(H, shape) -> list[list[float]]:
    """The 144x144 outline in image px, clipped to the frame (for the 'f' key in step C)."""
    import cv2
    h, w = shape[:2]
    quad = refined_corners(H).astype(np.float32)
    frame = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    area, inter = cv2.intersectConvexConvex(quad, frame)
    if area <= 0 or inter is None:
        return []
    return [[round(float(x), 1), round(float(y), 1)] for x, y in inter.reshape(-1, 2)]


# ---------------------------------------------------------------- drawing

def draw_grid(img, H, step=24, color=(0, 255, 255)):
    """Warp a 24-in grid + the 144x144 outline onto a full-res frame (in place)."""
    import cv2
    Hi = np.linalg.inv(H)
    for v in np.arange(0, FIELD + 0.1, step):
        for a, b in (([v, 0], [v, FIELD]), ([0, v], [FIELD, v])):
            seg = np.linspace(a, b, 30)
            p = np.round(project(Hi, seg)).astype(np.int32)
            edge = v in (0, FIELD)
            cv2.polylines(img, [p], False, (0, 0, 255) if edge else color, 3 if edge else 1, cv2.LINE_AA)
    return img


def verify_image(frame, H, polygon):
    """Left: frame + grid + floor polygon; right: top-down warp with the ideal grid."""
    import cv2
    left = frame.copy()
    if polygon and len(polygon) >= 3:
        ov = left.copy()
        cv2.fillPoly(ov, [np.round(np.asarray(polygon)).astype(np.int32)], (0, 255, 0))
        left = cv2.addWeighted(ov, 0.18, left, 0.82, 0)
        cv2.polylines(left, [np.round(np.asarray(polygon)).astype(np.int32)], True, (0, 255, 0), 2)
    draw_grid(left, H)
    top = cv2.warpPerspective(frame, topdown_matrix(H), (TOP, TOP))
    s = TOP / FIELD
    for v in np.arange(0, FIELD + 0.1, 24):
        q = int(round(v * s))
        cv2.line(top, (q, 0), (q, TOP), (0, 255, 255), 1)
        cv2.line(top, (0, q), (TOP, q), (0, 255, 255), 1)
    cv2.putText(top, "near (camera) side", (10, TOP - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    lh = TOP
    lw = int(round(left.shape[1] * lh / left.shape[0]))
    left = cv2.resize(left, (lw, lh), interpolation=cv2.INTER_AREA)
    return np.hstack([left, top])


# ---------------------------------------------------------------- yaml saving

def _num(x) -> str:
    x = float(x)
    if x.is_integer() and abs(x) < 1e9:
        return str(int(x))
    r = repr(x)
    if "e" in r or "n" in r:  # PyYAML (YAML 1.1) reads '1e-05' as a string: force '1.0000000000e-05'
        return "%.10e" % x
    return r


def _flow(v) -> str:
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_flow(x) for x in v) + "]"
    return _num(v)


def _block_end(lines, start, indent):
    """Index after the last line belonging to a key at `indent` that starts at `start`."""
    j = start + 1
    while j < len(lines):
        ln = lines[j]
        if ln.strip() and (len(ln) - len(ln.lstrip())) <= indent:
            break
        j += 1
    while j > start + 1 and not lines[j - 1].strip():  # don't swallow trailing blank lines
        j -= 1
    return j


def _set_key(lines, key, value, indent, lo, hi):
    """Replace or insert `key: value` at `indent` within lines[lo:hi]. Returns new list."""
    pat = re.compile(r"^" + " " * indent + re.escape(key) + r"\s*:")
    new = " " * indent + f"{key}: {value}"
    for i in range(lo, hi):
        if pat.match(lines[i]):
            j = _block_end(lines, i, indent)
            return lines[:i] + [new] + lines[j:]
    k = hi
    while k > lo and not lines[k - 1].strip():
        k -= 1
    return lines[:k] + [new] + lines[k:]


def update_yaml_text(text: str, cal_updates: dict, top_updates: dict) -> str:
    lines = text.splitlines()
    ci = next((i for i, ln in enumerate(lines) if re.match(r"^calibration\s*:\s*(#.*)?$", ln)), None)
    if ci is None:
        lines += ["calibration:"]
        ci = len(lines) - 1
    for k, v in cal_updates.items():
        end = _block_end(lines, ci, 0)
        sub = next((ln for ln in lines[ci + 1:end] if ln.strip() and not ln.lstrip().startswith("#")), "  x")
        ind = len(sub) - len(sub.lstrip()) or 2
        lines = _set_key(lines, k, _flow(v), ind, ci + 1, end)
    for k, v in top_updates.items():
        pat = re.compile(r"^" + re.escape(k) + r"\s*:")
        idx = next((i for i, ln in enumerate(lines) if pat.match(ln)), None)
        if idx is None:
            lines += [f"# {k} drawn with calib/field_mask.py (full-res px)", f"{k}: {_flow(v)}"]
        else:
            lines = lines[:idx] + [f"{k}: {_flow(v)}"] + lines[_block_end(lines, idx, 0):]
    return "\n".join(lines) + "\n"


def _close(a, b) -> bool:
    try:
        return np.allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=1e-7, atol=1e-6)
    except Exception:
        return False


def save_config(path, corners_px, extras, H, polygon) -> Path:
    """Write the calibration into the yaml (keeps comments), keep a .bak. Returns the .bak path."""
    import yaml
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    bak = path.with_suffix(path.suffix + ".bak")
    shutil.copyfile(path, bak)
    cal = {"image_points": [[round(float(x), 1), round(float(y), 1)] for x, y in corners_px],
           "extra_points": [[round(float(a), 1), round(float(b), 1), float(c), float(d)] for a, b, c, d in extras],
           "H": [[float(x) for x in row] for row in np.asarray(H, np.float64)]}
    poly = [[round(float(x), 1), round(float(y), 1)] for x, y in polygon]
    top = {"floor_polygon": poly}
    new = update_yaml_text(text, cal, top)
    ok = False
    try:
        old_cfg = yaml.safe_load(text) or {}
        cfg = yaml.safe_load(new) or {}
        c = cfg.get("calibration", {})
        ok = (all(_close(c.get(k), v) if v else c.get(k) == v for k, v in cal.items())
              and (_close(cfg.get("floor_polygon"), poly) if poly else cfg.get("floor_polygon") == poly)
              and all(cfg.get(k) == old_cfg.get(k) for k in old_cfg if k not in ("calibration", "floor_polygon"))
              and all(c.get(k) == old_cfg.get("calibration", {}).get(k)
                      for k in old_cfg.get("calibration", {}) if k not in cal))
    except Exception:
        ok = False
    if not ok:  # fall back: full dump (loses comments; .bak has them)
        print("warning: line-level yaml edit failed the round-trip check; rewriting the whole file (comments lost, see .bak)")
        cfg = yaml.safe_load(text) or {}
        cfg.setdefault("calibration", {}).update(cal)
        cfg["floor_polygon"] = poly
        new = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None)
    path.write_text(new, encoding="utf-8")
    return bak


# ---------------------------------------------------------------- GUI

def grab_frame(video, t):
    import cv2
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read frame at t={t}s from {video}")
    return f


class Canvas:
    """Frame padded by PAD px, scaled to DISPLAY_W. Maps display clicks back to full-res frame px."""

    def __init__(self, frame, win="field_mask"):
        import cv2
        self.frame = frame
        self.win = win
        self.base = cv2.copyMakeBorder(frame, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        self.scale = min(1.0, DISPLAY_W / self.base.shape[1])
        self.clicks: list = []
        self.undo = False
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self._cb)

    def to_full(self, dx, dy):
        return [dx / self.scale - PAD, dy / self.scale - PAD]

    def to_disp(self, x, y):
        return (int(round((x + PAD) * self.scale)), int(round((y + PAD) * self.scale)))

    def _cb(self, ev, x, y, *_):
        import cv2
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append(self.to_full(x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            self.undo = True

    def show(self, draw_fn, title):
        import cv2
        img = cv2.resize(self.base, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        draw_fn(img)
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(self.win, img)
        return cv2.waitKey(30) & 0xFF

    def take(self):
        c, self.clicks = self.clicks, []
        u, self.undo = self.undo, False
        return c, u


def _dot(img, p, label, color, cv):
    cv.circle(img, p, 6, color, -1, cv.LINE_AA)
    cv.circle(img, p, 7, (0, 0, 0), 1, cv.LINE_AA)
    cv.putText(img, label, (p[0] + 9, p[1] - 9), cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv.LINE_AA)


ENTER = (13, 10)
ESC = 27


def step_corners(cv, can, old):
    pts: list = []
    while True:
        def draw(img):
            if old:
                q = [can.to_disp(*p) for p in old]
                cv.polylines(img, [np.int32(q)], True, (120, 120, 120), 1, cv.LINE_AA)
                for p, n in zip(q, CORNER_NAMES):
                    _dot(img, p, "old " + n, (150, 150, 150), cv)
            q = [can.to_disp(*p) for p in pts]
            if len(q) > 1:
                cv.polylines(img, [np.int32(q)], len(q) == 4, (0, 255, 0), 2, cv.LINE_AA)
            for p, n in zip(q, CORNER_NAMES):
                _dot(img, p, n, (0, 255, 0), cv)
        nxt = CORNER_NAMES[len(pts)] if len(pts) < 4 else "done - Enter to accept"
        k = can.show(draw, f"A: click corner {min(len(pts) + 1, 4)}/4: {nxt}   (u/right-click undo, r reset, "
                           f"Enter accept{', Enter now keeps old' if not pts and old else ''}, Esc quit)")
        c, u = can.take()
        for p in c:
            if len(pts) < 4:
                pts.append(p)
        if (u or k == ord("u")) and pts:
            pts.pop()
        if k == ord("r"):
            pts = []
        if k == ESC:
            return None
        if k in ENTER:
            if len(pts) == 4:
                return pts
            if not pts and old:
                return [list(map(float, p)) for p in old]


def print_landmarks():
    print("\nLandmarks (field inches; x along the near wall left->right, y away from camera):")
    for i, (n, (x, y)) in enumerate(landmarks()):
        print(f"  {i:2d}  {n:24s} ({x:g},{y:g})")
    print("  or type 'fx,fy' for any other floor point, empty = drop this click\n")


def guided_points():
    """Order for the guided landmark step: far wall, side walls, then interior 24-in tile crossings
    (the hard-to-see middle: around/behind the hives), then the near wall (often under the score bar)."""
    lm = dict(landmarks())
    order = [f"far wall seam x={v}" for v in (24, 48, 96, 120)] + ["far wall mid"]
    order += [f"left wall seam y={v}" for v in (24, 48, 96, 120)] + ["left wall mid"]
    order += [f"right wall seam y={v}" for v in (24, 48, 96, 120)] + ["right wall mid"]
    pts = [(n, lm[n]) for n in order]
    for y in (120, 96, 72, 48, 24):
        for x in (24, 48, 72, 96, 120):
            pts.append((f"tile crossing x={x} y={y}" if (x, y) != (72, 72) else "field centre", (float(x), float(y))))
    pts += [(f"near wall seam x={v}", lm[f"near wall seam x={v}"]) for v in (24, 48, 96, 120)] + [("near wall mid", lm["near wall mid"])]
    return pts


def step_extras(cv, can, corners):
    """Guided, click-only: one known floor point at a time, crosshair at where the current fit puts it.
    Click where it really is, 's' skips it, 'u' undoes the last one, Enter finishes, 'n' skips the whole step."""
    extras: list = []
    todo = guided_points()
    i = 0
    while True:
        H = fit_H(corners, extras)
        Hi = np.linalg.inv(H)
        if i >= len(todo):
            return extras
        name, (fx, fy) = todo[i]
        guess = project(Hi, [[fx, fy]])[0]
        full = draw_grid(can.frame.copy(), H)
        pad = cv.copyMakeBorder(full, PAD, PAD, PAD, PAD, cv.BORDER_CONSTANT, value=(60, 60, 60))
        bg = cv.resize(pad, None, fx=can.scale, fy=can.scale, interpolation=cv.INTER_AREA)

        def draw(img):
            img[:] = cv.resize(bg, (img.shape[1], img.shape[0])) if bg.shape != img.shape else bg
            for p, n in zip(corners, CORNER_NAMES):
                _dot(img, can.to_disp(*p), n, (0, 255, 0), cv)
            for px, py, ex, ey in extras:
                _dot(img, can.to_disp(px, py), "", (255, 0, 255), cv)
            g = can.to_disp(*guess)
            cv.drawMarker(img, g, (0, 255, 255), cv.MARKER_CROSS, 40, 2)
            cv.putText(img, name, (g[0] + 12, g[1] - 12), 0, 0.7, (0, 0, 0), 4)
            cv.putText(img, name, (g[0] + 12, g[1] - 12), 0, 0.7, (0, 255, 255), 2)
        k = can.show(draw, f"B {i + 1}/{len(todo)}: click the real '{name}' (yellow cross = current guess)  "
                           f"s skip | u undo | Enter done | n skip step | Esc quit   [{len(extras)} placed]")
        c, u = can.take()
        if c:
            p = c[-1]
            extras.append([p[0], p[1], fx, fy])
            try:
                fit_H(corners, extras)
                i += 1
            except ValueError:
                extras.pop()
        if k == ord("s"):
            i += 1
        if (u or k == ord("u")) and extras:
            extras.pop(); i = max(0, i - 1)
        if k == ESC:
            return None
        if k == ord("n"):
            return []
        if k in ENTER:
            return extras


def step_polygon(cv, can, H, old):
    pts: list = []
    while True:
        def draw(img):
            if old:
                cv.polylines(img, [np.int32([can.to_disp(*p) for p in old])], True, (150, 150, 150), 1, cv.LINE_AA)
            q = [can.to_disp(*p) for p in pts]
            if len(q) > 1:
                cv.polylines(img, [np.int32(q)], True, (0, 255, 0), 2, cv.LINE_AA)
            for i, p in enumerate(q):
                _dot(img, p, str(i + 1), (0, 255, 0), cv)
        k = can.show(draw, f"C: click around the visible floor ({len(pts)} pts)   (u undo, r reset, "
                           f"f fill from field outline, Enter accept{', Enter now keeps old' if not pts and old else ''}, Esc quit)")
        c, u = can.take()
        pts += c
        if (u or k == ord("u")) and pts:
            pts.pop()
        if k == ord("r"):
            pts = []
        if k == ord("f"):
            pts = field_outline_polygon(H, can.frame.shape)
        if k == ESC:
            return None
        if k in ENTER:
            if len(pts) >= 3:
                return pts
            if not pts and old:
                return old


def step_verify(cv, H, frame, polygon):
    img = verify_image(frame, H, polygon)
    s = min(1.0, DISPLAY_W / img.shape[1])
    img = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    cv.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv.putText(img, "D: do grid lines sit on the tile seams?  Enter save, b back to step A, Esc quit (no save)",
               (10, 24), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv.LINE_AA)
    while True:
        cv.imshow("field_mask", img)
        k = cv.waitKey(30) & 0xFF
        if k in ENTER:
            return "save"
        if k == ESC:
            return "quit"
        if k == ord("b"):
            return "back"


def main(argv=None):
    import cv2
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--t", type=float, default=100.0, help="seconds into the video")
    ap.add_argument("--config", required=True, help="broadcast yaml to update")
    a = ap.parse_args(argv)
    frame = grab_frame(a.video, a.t)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8")) or {}
    cal = cfg.get("calibration") or {}
    fp = cal.get("field_points")
    if fp and not _close(fp, CORNER_FIELD):
        raise SystemExit(f"config field_points {fp} differ from {CORNER_FIELD}; this tool assumes the 4 mat corners")
    old_corners = cal.get("image_points")
    old_poly = cfg.get("floor_polygon")
    can = Canvas(frame)
    saved = False
    while True:
        corners = step_corners(cv2, can, old_corners)
        extras = None if corners is None else step_extras(cv2, can, corners)
        if extras is None:
            break
        H = fit_H(corners, extras)
        print("\nfit residuals (field inches): " + ", ".join(f"{n} {e:.1f}" for n, e in residuals(H, corners, extras)))
        poly = step_polygon(cv2, can, H, old_poly)
        if poly is None:
            break
        r = step_verify(cv2, H, frame, poly)
        if r == "back":
            old_corners, old_poly = corners, poly
            continue
        if r == "save":
            rc = refined_corners(H)
            bak = save_config(a.config, rc, extras, H, poly)
            saved = True
            print(f"saved {a.config} (backup {bak})")
            print("image_points (re-projected from H):", [[round(float(x), 1), round(float(y), 1)] for x, y in rc])
        break
    if not saved:
        print("quit without saving")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
