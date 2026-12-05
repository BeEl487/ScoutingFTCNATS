"""Shot checker: flying-ball tracks -> shots, shooter, make/miss, still time before the shot.

Balls: yellow blobs anywhere in the flight zone (field polygon extended up to the hive tops).
Tracks: nearest-neighbour linking frame to frame. A shot = a track that rises >= RISE_PX.
Shooter = robot slot whose box is nearest the track start. Make = ball does NOT fall back down >= FALL_PX after its apex (or ends in a hive).
Still time = how long the shooter's field speed stayed < STILL_IN_S right before release.
"""
import cv2
import numpy as np
import pandas as pd

FALL_PX = 80
RISE_PX, LINK_PX, MAX_GAP, MIN_LEN = 70, 110, 3, 4
STILL_IN_S = 6.0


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


def find_shots(tracks, tr, hives, Hm, fps):
    """tr: slot track table (frame, slot, x, y, seen, team, box). Returns shots DataFrame."""
    # robot field speed for still time
    g = cv2.perspectiveTransform(tr[["x", "y"]].to_numpy(np.float32)[None], Hm)[0]
    tr = tr.assign(gx=g[:, 0], gy=g[:, 1]).sort_values(["slot", "frame"])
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
        entered = any(in_box(x, y, h, 25) for h in hives for _, x, y in a[k:])
        made = entered or fell < FALL_PX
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
