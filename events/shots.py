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
    for ti, t in enumerate(tracks):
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
                         outcome="made" if made else "miss", inferred=False, confidence=1.0, trk=ti,
                         path=a[:, :3].tolist()))
    return pd.DataFrame(rows)


def stats(shots, teams):
    out = []
    for t in teams:
        s = shots[shots.team == t] if len(shots) else shots
        n = len(s); mk = int(s.made.sum()) if n else 0
        inf = int(s.inferred.sum()) if n and "inferred" in s else 0
        out.append(dict(team=t, shots=n, makes=mk, makes_inferred=inf, misses=n - mk, acc=(mk / n if n else None),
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


# ---------------------------------------------------------------------------------------------
# Occluded-shot inference. Shots into the far/back side of a hive (or a hive tipped away) rise and
# then vanish behind the basket / people, so the track never shows the entry. We guess "made" for
# a launched ball that disappears while heading up/into a hive's (expanded) region and isn't seen
# falling back out nearby within REAPPEAR_S. Robots in a shooting session get looser thresholds.
# ---------------------------------------------------------------------------------------------
REAPPEAR_S = 0.7
HIVE_PAD = dict(side=60, up=170, down=25)   # expansion of the hive box: backward = up in the image


def _hive_hit(x, y, hv):
    for hx, hy, hw, hh, *_ in hv:
        if hx - HIVE_PAD["side"] <= x <= hx + hw + HIVE_PAD["side"] and hy - HIVE_PAD["up"] <= y <= hy + hh + HIVE_PAD["down"]:
            return (hx, hy, hw, hh)
    return None


def _shooter_at(by, f0, x0, y0):
    cand, shooter, sd = by.get(int(f0)), None, 1e9
    if cand is not None:
        for r in cand.itertuples():
            if r.box is not None and r.seen:
                x1, y1, x2, y2 = r.box
                d = np.hypot(np.clip(x0, x1, x2) - x0, np.clip(y0, y1 - 60, y2) - y0)
            else:
                d = np.hypot(r.x - x0, r.y - 60 - y0)
            if d < sd:
                shooter, sd = r, d
    return shooter, sd


def infer_occluded(tracks, shots, tr, hives, fps, hive_at=None, sess=None):
    """Upgrade misses / add new shots that vanished into a hive's region. Returns a new shots DataFrame
    (outcome 'made_inferred', inferred=True, confidence 0-1)."""
    shots = shots.copy() if shots is not None and len(shots) else pd.DataFrame(
        columns=["f_start", "f_end", "team", "made", "still_s", "outcome", "inferred", "confidence", "trk", "path"])
    used = set(shots.trk.astype(int)) if len(shots) else set()
    by = {f: s for f, s in tr.groupby("frame")}
    starts = [(t[0][0], t[0][1], t[0][2], t) for t in tracks]
    reap = int(REAPPEAR_S * fps)

    def in_session(team, f):
        if sess is None or not len(sess) or team == "?":
            return False
        s = sess[sess.team == team]
        return bool(((s.f_still - fps <= f) & (s.f_move + fps >= f)).any())

    def judge(a):
        """-> (confidence, hive) if this track looks like a ball that went out of sight into a hive."""
        k = int(np.argmin(a[:, 2])); fell = a[k:, 2].max() - a[k, 2]
        if fell > 30:   # seen coming back down: the existing make/miss logic decides
            return None
        fe, xe, ye = a[-1]
        m = min(3, len(a) - 1)
        vx, vy = (a[-1, 1] - a[-1 - m, 1]) / max(1, a[-1, 0] - a[-1 - m, 0]), (a[-1, 2] - a[-1 - m, 2]) / max(1, a[-1, 0] - a[-1 - m, 0])
        hv = hive_at(int(fe)) if callable(hive_at) else [tuple(h) + ("?",) for h in hives]
        hv = hv or [tuple(h) + ("?",) for h in hives]
        hit, direct = _hive_hit(xe, ye, hv), True
        if hit is None:   # extrapolate a few frames along its last velocity
            direct = False
            for j in range(1, 7):
                hit = _hive_hit(xe + vx * j, ye + vy * j + 0.5 * j * j, hv)
                if hit:
                    break
        if hit is None:
            return None
        # seen falling back out nearby soon after -> not a hidden make. Balls moving inside the basket
        # don't count: the reappearing ball must start outside the hive and drop below its bottom edge.
        bottom = hit[1] + hit[3]
        for sf, sx, sy, t2 in starts:
            if fe < sf <= fe + reap and np.hypot(sx - xe, sy - ye) < 250 and len(t2) >= 3 \
                    and not any(in_box(sx, sy, h, 0) for h in hives) and t2[-1][2] > max(sy + 60, bottom + 20):
                return None
        conf = 0.45 + (0.15 if direct else 0.0) + (0.1 if vy < 0 else 0.0)
        return conf, hit

    rows = []
    # 1) visible shots called "miss" only because the ball vanished at the back of the hive
    for i, r in shots.iterrows():
        if r.made:
            continue
        j = judge(np.array(r.path))
        if j:
            c = j[0] + 0.1 + (0.05 if r.still_s >= 0.3 else 0) - (0.15 if r.team == "?" else 0)
            shots.loc[i, ["made", "outcome", "inferred", "confidence"]] = [True, "made_inferred", True, round(min(.85, c), 2)]
    # 2) short / low tracks not counted as shots at all
    last_end = [(int(r.f_end), r.path[-1][1], r.path[-1][2]) for r in shots.itertuples()]
    for ti, t in enumerate(tracks):
        if ti in used or len(t) < 3:
            continue
        a = np.array(t); f0, x0, y0 = a[0]
        if any(in_box(x0, y0, h, 0) for h in hives):
            continue
        rise = y0 - a[:, 2].min()
        if rise < 30 or a[min(2, len(a) - 1), 2] > y0 - 12:   # must leave upward fast (launched)
            continue
        if any(0 <= f0 - fe <= fps / 2 and np.hypot(x0 - xe, y0 - ye) < 150 for fe, xe, ye in last_end):
            continue   # fragment of a ball already counted
        shooter, sd = _shooter_at(by, f0, x0, y0)
        team = shooter.team if shooter is not None and sd < 220 else "?"
        ses = in_session(team, f0)
        if team == "?" or not (rise >= 50 and len(t) >= 4 and sd < 160 or ses and sd < 220):
            continue
        j = judge(a)
        if not j:
            continue
        c = j[0] - 0.05 + (0.1 if ses else 0) + (0.05 if rise >= RISE_PX else 0)
        rows.append(dict(f_start=int(f0), f_end=int(a[-1, 0]), team=team, made=True, still_s=0.0,
                         outcome="made_inferred", inferred=True, confidence=round(min(.8, c), 2), trk=ti,
                         path=a[:, :3].tolist()))
        last_end.append((int(a[-1, 0]), a[-1, 1], a[-1, 2]))
    if rows:
        shots = pd.concat([shots, pd.DataFrame(rows)], ignore_index=True)
    shots["made"] = shots.made.astype(bool); shots["inferred"] = shots.inferred.astype(bool)
    return shots.sort_values("f_start").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Score bar cross-check: alliance score on the broadcast overlay, read every ~0.5 s.
# ---------------------------------------------------------------------------------------------
OVERLAY_DEFAULTS = {"red_hive": [232, 975, 70, 60], "blue_hive": [1605, 975, 55, 60]}   # bottom layout, S1 main


def read_score(img, box, reader, dark=False):
    """OCR an overlay number in box [x,y,w,h]: big white score digits (dark=False) or the black hive-count
    digit on its white box (dark=True). Returns int or None."""
    x, y, w, h = box
    c = img[y:y + h, x:x + w]
    if c.size == 0:
        return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 0), (180, 255, 100)) if dark else cv2.inRange(hsv, (0, 0, 190), (180, 70, 255))
    if m.mean() < 5:
        return None
    m = cv2.copyMakeBorder(255 - m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    if dark:
        m = cv2.resize(m, None, fx=2, fy=2)
    txt = "".join(t for _, t, cf in reader.readtext(m, allowlist="0123456789", detail=1) if cf > 0.3)
    return int(txt) if txt.isdigit() and len(txt) <= 3 else None


def smooth_scores(raw, fps, cols=("red", "blue", "red_hive", "blue_hive")):
    """raw: list of dicts {frame, red, blue, red_hive, blue_hive}. Counts only go up: a new value is accepted
    when the next two good reads agree it is >= that value (kills single-frame OCR glitches)."""
    out = {}
    cols = [c for c in cols if any(r.get(c) is not None for r in raw)]
    for col in cols:
        vals = [(r["frame"], r[col]) for r in raw if r.get(col) is not None]
        cur, series = None, []
        for i, (f, v) in enumerate(vals):
            nxt = [w for _, w in vals[i + 1:i + 3]]
            if cur is None:
                if len(nxt) == 2 and all(w == v for w in nxt):
                    cur = v
            elif v > cur and v - cur <= 40 and len(nxt) == 2 and all(w >= v for w in nxt):
                cur = v
            series.append((f, cur))
        out[col] = dict(series)
    fr = sorted({r["frame"] for r in raw})
    return pd.DataFrame(dict(frame=fr, **{c: [out[c].get(f) for f in fr] for c in cols})).ffill()


def point_value(game_cfg_path="configs/biobuzz.yaml"):
    """Points per scored ball, or None while configs/biobuzz.yaml is still a placeholder."""
    try:
        txt = open(game_cfg_path).read()
    except OSError:
        return None
    if "PLACEHOLDER" in txt.upper():
        return None
    import yaml
    return ((yaml.safe_load(txt).get("points") or {}).get("cell") or {}).get("teleop")


def score_crosscheck(scores, shots, tr, alliance, fps, sess=None, hives=(), lag_s=2.0):
    """For each overlay increase with no make by that alliance in the preceding lag_s, add an inferred make
    (or upgrade a recent miss). Uses the hive ball count (<al>_hive, one step = that many balls) when it was
    readable, else the alliance score (one step = 1 ball, or delta/points if the game config is real).
    Returns (shots, steps table)."""
    shots = shots.copy()
    pv = point_value()
    teams_of = {al: [t for t, a in alliance.items() if a == al] for al in ("red", "blue")}
    by = {f: s for f, s in tr.groupby("frame")}
    claimed, steps, new = set(), [], []
    for al in ("red", "blue"):
        if al not in scores or scores[al].notna().sum() == 0:   # score bar not readable (wrong layout boxes): skip
            continue
        key = al + "_hive" if al + "_hive" in scores and scores[al + "_hive"].notna().sum() > len(scores) / 2 else al
        s = scores[["frame", key]].dropna()
        prev = None
        for f, v in zip(s.frame, s[key]):
            if prev is not None and v > prev:
                d = int(v - prev)
                # Manual (BIOBUZZ 10.5.5): the live score moves only for HIVE TIPs (+20), LEAVE (+3), PARK (+5);
                # pollen-in-cell points (2 each) are only added when everything is at rest. The hive digit counts TIPs.
                # A TIP means a ball has just gone in, so each TIP must have >= 1 make by that alliance just before it.
                n_balls = d if key.endswith("_hive") else d // 20
                if n_balls <= 0:   # leave/park/foul points: not shot evidence
                    steps.append(dict(frame=int(f), alliance=al, signal=key, score_from=int(prev), score_to=int(v), delta=d,
                                      balls=0, detected_makes=0, inferred_added=0,
                                      how={3: "leave", 6: "leave x2", 5: "park", 10: "park x2/leave+..."}.get(d, "other")))
                    prev = v
                    continue
                win = shots[shots.team.isin(teams_of[al]) & shots.made & (shots.f_end >= f - lag_s * fps) &
                            (shots.f_end <= f + 0.5 * fps) & ~shots.index.isin(claimed)]
                matched = list(win.index[:n_balls]); claimed.update(matched)
                added, how = 0, ""
                for _ in range(n_balls - len(matched)):
                    # a recent visible "miss" by this alliance is the most likely culprit
                    miss = shots[shots.team.isin(teams_of[al]) & ~shots.made & (shots.f_end >= f - (lag_s + 1) * fps) &
                                 (shots.f_end <= f + 0.5 * fps) & ~shots.index.isin(claimed)]
                    if len(miss):
                        i = miss.index[-1]
                        shots.loc[i, ["made", "outcome", "inferred", "confidence"]] = [True, "made_inferred", True, 0.5]
                        claimed.add(i); added += 1; how = "upgraded miss"; continue
                    # else: robot in a shooting session now, else the one that launched most recently
                    team, conf = None, 0.3
                    if sess is not None and len(sess):
                        cs = sess[sess.team.isin(teams_of[al]) & (sess.f_still - fps <= f) & (sess.f_move + lag_s * fps >= f)]
                        if len(cs):
                            team = cs.sort_values("f_move").team.iloc[-1]; conf = 0.35
                    if team is None:
                        rec = shots[shots.team.isin(teams_of[al]) & (shots.f_start <= f) & (shots.f_start >= f - 6 * fps)]
                        if len(rec):
                            team, conf = rec.sort_values("f_start").team.iloc[-1], 0.25
                    if team is None:
                        team, conf = "?" + al, 0.1
                    fs = int(max(0, f - fps))
                    path = []
                    rr = by.get(fs)
                    if rr is not None and (rr.team == team).any():
                        r = rr[rr.team == team].iloc[0]
                        hc = min(hives, key=lambda h: abs(h[0] + h[2] / 2 - r.x)) if len(hives) else None
                        path = [(fs, float(r.x), float(r.y) - 60)] + ([(fs, hc[0] + hc[2] / 2, hc[1] + hc[3] / 2)] if hc else [])
                    new.append(dict(f_start=fs, f_end=fs, team=team, made=True, still_s=0.0, outcome="made_inferred",
                                    inferred=True, confidence=conf, trk=-1, path=path, source="score"))
                    added += 1; how = "added (score only)"
                steps.append(dict(frame=int(f), alliance=al, signal=key, score_from=int(prev), score_to=int(v), delta=d,
                                  balls=n_balls, detected_makes=len(matched), inferred_added=added, how=how))
            prev = v
    if new:
        shots = pd.concat([shots, pd.DataFrame(new)], ignore_index=True)
    if "source" not in shots:
        shots["source"] = None
    shots["source"] = shots.source.fillna("track")
    shots["made"] = shots.made.astype(bool); shots["inferred"] = shots.inferred.astype(bool)
    return shots.sort_values("f_start").reset_index(drop=True), pd.DataFrame(steps)
