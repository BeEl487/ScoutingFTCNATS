"""Shot checker: flying-ball tracks -> shots, shooter, make/miss, still time before the shot.

Balls: yellow blobs anywhere in the flight zone (field polygon extended up to the hive tops).
Tracks: nearest-neighbour linking frame to frame. A shot = a track that rises >= RISE_PX.
Shooter = robot slot whose box is nearest the track start. Make = after its apex the ball is >= 2 frames horizontally inside a hive (colour-tracked every few frames, so tipping is handled) and does not drop out below it.
Still time = how long the shooter's field speed stayed < STILL_IN_S right before release.
"""
import cv2
import numpy as np
import pandas as pd

FALL_PX = 80
RISE_PX, LINK_PX, MAX_GAP, MIN_LEN = 90, 75, 3, 6
STILL_IN_S = 8.0


def flight_mask(shape, field_px, hives):
    h, w = shape[:2]
    pts = [np.float32(field_px)] + [np.float32([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]) for x, y, bw, bh in hives]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [cv2.convexHull(np.vstack(pts)).astype(np.int32)], 255)
    m[825:] = 0
    return m


def yellow_balls(img, mask):
    s = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    y = cv2.inRange(hsv, (18, 110, 140), (38, 255, 255)) & mask
    y = cv2.morphologyEx(y, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(y)
    ok = (st[1:, 4] >= 12) & (st[1:, 4] <= 400)
    return cen[1:][ok] * 2


def find_hives(img, roi):
    """Red/blue hive baskets by colour inside roi [x,y,w,h] (full-res). Returns list of (x,y,w,h,colour).
    Works whichever way the hives are tipped (the coloured frame is always visible)."""
    x0, y0, w, h = roi
    c = cv2.resize(img[y0:y0 + h, x0:x0 + w], (w // 2, h // 2))
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    out = []
    masks = {"red": cv2.inRange(hsv, (0, 140, 110), (8, 255, 255)) | cv2.inRange(hsv, (170, 140, 110), (180, 255, 255)),
             "blue": cv2.inRange(hsv, (100, 150, 100), (125, 255, 255))}
    for col, m in masks.items():
        m = cv2.dilate(m, np.ones((9, 9), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        for bx, by, bw, bh, a in st[1:]:
            if a > 1500 and bw > 40 and bh > 30:
                out.append((x0 + bx * 2, y0 + by * 2, bw * 2, bh * 2, col))
    return out


def link(dets_by_frame):
    """dets_by_frame: list of Nx2 arrays -> list of tracks [(frame, x, y), ...]"""
    live, done = [], []
    for f, d in enumerate(dets_by_frame):
        used = set()
        for t in live:
            lf, lx, ly = t[-1]
            if len(t) >= 2:  # constant-velocity prediction
                vx, vy = (lx - t[-2][1]) / (lf - t[-2][0]), (ly - t[-2][2]) / (lf - t[-2][0])
                lx, ly = lx + vx * (f - lf), ly + vy * (f - lf)
            if len(d) == 0:
                continue
            dist = np.hypot(d[:, 0] - lx, d[:, 1] - ly)
            dist[list(used)] = 1e9
            j = int(np.argmin(dist))
            if dist[j] < LINK_PX:
                t.append((f, float(d[j, 0]), float(d[j, 1]))); used.add(j)
        for j in range(len(d)):
            if j not in used:
                live.append([(f, float(d[j, 0]), float(d[j, 1]))])
        keep = []
        for t in live:
            (done if f - t[-1][0] > MAX_GAP else keep).append(t)
        live = keep
    return done + live


def in_box(x, y, b, pad=15):
    bx, by, bw, bh = b
    return bx - pad <= x <= bx + bw + pad and by - pad <= y <= by + bh + pad


def find_shots(tracks, tr, hives, Hm, fps, hive_at=None):
    """tr: slot track table (frame, slot, x, y, seen, team, box). Returns shots DataFrame."""
    # robot field speed for still time
    g = cv2.perspectiveTransform(tr[["x", "y"]].to_numpy(np.float32)[None], Hm)[0]
    tr = tr.assign(gx=g[:, 0], gy=g[:, 1]).sort_values(["slot", "frame"])
    sm = max(5, int(fps / 2))
    tr["gx"] = tr.groupby("slot").gx.transform(lambda v: v.rolling(sm, center=True, min_periods=1).median())
    tr["gy"] = tr.groupby("slot").gy.transform(lambda v: v.rolling(sm, center=True, min_periods=1).median())
    w = max(5, int(fps / 2))
    tr["spd"] = tr.groupby("slot").apply(
        lambda s: np.hypot(s.gx.diff(w), s.gy.diff(w)) / (w / fps), include_groups=False).reset_index(level=0, drop=True)
    by = {f: s for f, s in tr.groupby("frame")}
    rows = []
    for t in tracks:
        if len(t) < MIN_LEN:
            continue
        a = np.array(t)
        f0, x0, y0 = a[0]
        if y0 - a[:, 2].min() < RISE_PX or in_box(x0, y0, hives[0], 0) or in_box(x0, y0, hives[1], 0):
            continue
        # must rise early (launched), not a ball dropping out of a hive
        if a[min(3, len(a) - 1), 2] > y0 - 10:
            continue
        cand = by.get(int(f0))
        shooter, sd = None, 1e9
        if cand is not None:
            for _, r in cand.iterrows():
                if r.box is not None and r.seen:
                    x1, y1, x2, y2 = r.box
                    d = np.hypot(np.clip(x0, x1, x2) - x0, np.clip(y0, y1 - 60, y2) - y0)
                else:
                    d = np.hypot(r.x - x0, r.y - 60 - y0)
                if d < sd:
                    shooter, sd = r, d
        team = shooter.team if shooter is not None and sd < 220 else "?"
        fe, xe, ye = a[-1]
        # make unless the ball is seen falling back down after its apex (and doesn't end in a hive)
        k = int(np.argmin(a[:, 2])); fell = a[k:, 2].max() - a[k, 2]
        hv = hive_at(int(a[k][0])) if callable(hive_at) else hives
        inside = [h for h in hv if sum(1 for _, x, y in a[k:] if h[0] <= x <= h[0] + h[2] and h[1] <= y <= h[1] + h[3]) >= 2]
        dropped_out = inside and ye > max(h[1] + h[3] for h in inside) + 60
        made = bool(inside) and not dropped_out
        still = 0.0
        if shooter is not None and team != "?":
            s = tr[(tr.slot == shooter.slot) & (tr.frame <= f0)].sort_values("frame", ascending=False)
            for v in s.spd.fillna(0):
                if v > STILL_IN_S:
                    break
                still += 1 / fps
        rows.append(dict(f_start=int(f0), f_end=int(fe), team=team, made=bool(made), still_s=round(still, 2),
                         path=a[:, :3].tolist()))
    return pd.DataFrame(rows)


def stats(shots, teams):
    out = []
    for t in teams:
        s = shots[shots.team == t] if len(shots) else shots
        n = len(s); mk = int(s.made.sum()) if n else 0
        out.append(dict(team=t, shots=n, makes=mk, misses=n - mk, acc=(mk / n if n else None),
                        still_med_s=(float(s.still_s.median()) if n else None)))
    return pd.DataFrame(out)


def shooting_sessions(shots, tr, Hm, fps, still_in_s=STILL_IN_S, min_still_s=0.3):
    """Still intervals (smoothed field speed < still_in_s) that contain >= 1 shot by that robot.
    spinup_s = still start -> first release; burst_s = first -> last release; total_s = still start -> moves again."""
    if shots is None or not len(shots):
        return pd.DataFrame()
    g = cv2.perspectiveTransform(tr[["x", "y"]].to_numpy(np.float32)[None], Hm)[0]
    t = tr.assign(gx=g[:, 0], gy=g[:, 1]).sort_values(["team", "frame"])
    sm, w = max(5, int(fps / 2)), max(5, int(fps / 2))
    rows = []
    for team, d in t.groupby("team"):
        gx = d.gx.rolling(sm, center=True, min_periods=1).median().to_numpy()
        gy = d.gy.rolling(sm, center=True, min_periods=1).median().to_numpy()
        spd = np.r_[np.zeros(w), np.hypot(gx[w:] - gx[:-w], gy[w:] - gy[:-w]) / (w / fps)]
        still = spd < still_in_s
        fr = d.frame.to_numpy()
        ts = shots[shots.team == team]
        i = 0
        while i < len(still):
            if not still[i]:
                i += 1; continue
            j = i
            while j < len(still) and still[j]:
                j += 1
            a, b = fr[i], fr[j - 1]
            ss = ts[(ts.f_start >= a) & (ts.f_start <= b)]
            if len(ss) and (b - a) / fps >= min_still_s:
                f1, f2 = ss.f_start.min(), ss.f_start.max()
                rows.append(dict(team=team, f_still=int(a), f_move=int(b), shots=len(ss), makes=int(ss.made.sum()),
                                 spinup_s=round((f1 - a) / fps, 2), burst_s=round((f2 - f1) / fps, 2),
                                 total_s=round((b - a) / fps, 2)))
            i = j
    return pd.DataFrame(rows)
