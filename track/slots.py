"""Fixed 4-robot slot tracker + plate-OCR identity + quick review video.

Works on an existing run dir (robot_dets/ball_dets parquet). Each robot is one slot with a
constant-velocity Kalman filter in image ground-point space; when a robot is hidden (person
leaning over, merged with another robot) its slot coasts on the prediction and is drawn dashed.
Team = whole-window vote of plate OCR reads per slot, assigned one-to-one (Hungarian).

python -m track.slots --video videos/matches/Q01.mp4 --run data/matches/Q01_live --start 102 --duration 72
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MAX_W, MAX_H, MIN_W = 300, 260, 50       # px at 1920x1080: drop blobs bigger than one robot
GATE = 140                               # px: max jump between prediction and detection
# No coast timeout: once a robot has been seen it is never "lost" again (it holds/estimates its position).
# Before its first confident sighting a robot is explicitly lost (see mark_lost / patch_export).
CLAMP = int(__import__("os").environ.get("SCOUT_CLAMP", 1))
# Hidden slots move by the damped constant-velocity prediction (velocity x0.9 per frame) or optical flow, so they cannot teleport.
OCR_EVERY = int(__import__("os").environ.get("SCOUT_OCR_EVERY", 6))   # frames (pipeline.overnight may lower it)
NEAR_WALL_PX = float(__import__("os").environ.get("SCOUT_NEAR_WALL_PX", 40))   # floor-outline slack below y=700 px


class Slot:
    def __init__(self, sid, xy, f):
        self.id, self.x, self.P = sid, np.array([xy[0], xy[1], 0, 0], float), np.eye(4) * 50
        self.last, self.box, self.votes = f, None, {}

    def predict(self):
        F = np.eye(4); F[0, 2] = F[1, 3] = 1
        self.x = F @ self.x; self.x[2:] *= 0.9
        self.P = F @ self.P @ F.T + np.diag([4, 4, 2, 2])

    def update(self, xy, box, f):
        H = np.eye(2, 4); S = H @ self.P @ H.T + np.eye(2) * 25
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(xy) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.last, self.box = f, box


def clamp_to_poly(xy, poly):
    """Nearest point inside polygon (cv2 contour, float32 Nx1x2); unchanged if already inside."""
    slack = NEAR_WALL_PX if xy[1] > 700 else 5   # same slack the detections get
    if cv2.pointPolygonTest(poly, (float(xy[0]), float(xy[1])), True) >= -slack:
        return xy
    best, bd = xy, 1e18
    pts = poly.reshape(-1, 2)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        ab = b - a; t = np.clip(np.dot(np.asarray(xy) - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        c = a + t * ab; d = np.hypot(*(c - xy))
        if d < bd:
            best, bd = c, d
    return best


def hive_mask_boxes(bc):
    return [tuple(b) for b in bc.get("hive_boxes", [])]


def in_any(cx, cy, boxes):
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in boxes)


def _flow_step(prev, cur, pts, max_shift=30):
    """Lucas-Kanade on a slot's feature points (half-res gray). Returns (median dx, dy full-res, kept pts)."""
    if pts is None or len(pts) < 4:
        return None, None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 4:
        return None, None
    d = nxt[ok] - pts[ok]
    dx, dy = np.median(d[:, 0, 0]), np.median(d[:, 0, 1])
    keep = np.hypot(d[:, 0, 0] - dx, d[:, 0, 1] - dy) < 3   # points moving with the robot, not a passing arm
    if keep.sum() < 4 or abs(dx) * 2 > max_shift or abs(dy) * 2 > max_shift:
        return None, None
    return (dx * 2, dy * 2), nxt[ok][keep]


def _seed(gray, box, field_mask_h):
    x1, y1, x2, y2 = [int(v / 2) for v in box]
    m = np.zeros_like(gray); m[max(0, y1):y2, max(0, x1):x2] = 255
    m &= field_mask_h
    return cv2.goodFeaturesToTrack(gray, 40, 0.01, 4, mask=m)


def track(rd, fps, n_frames, hives, video=None, start=0.0, field_px=None, exclude=(), floor_px=None, hive_roi=None):
    """Detections (background-subtraction blobs) + per-robot optical flow.
    When a robot has no clean detection (covered, merged with another robot or a person) its slot moves
    with the optical flow of its own feature points instead of freezing."""
    rd = rd[(rd.x2 - rd.x1 >= MIN_W)].copy()
    rd["cx"], rd["gy"] = (rd.x1 + rd.x2) / 2, rd.y2 - (rd.y2 - rd.y1) * 0.15
    rd = rd[[not in_any(cx, y, list(exclude)) for cx, y in zip(rd.cx, rd.y2)]]   # sign: judge by bottom edge
    if field_px is not None:   # robot = one ground point; it must be on the field (drops feet/people at the wall)
        if floor_px:   # hand-marked floor outline (calib.field_mask): trust it exactly
            poly = np.float32(floor_px).reshape(-1, 1, 2)
            # near the camera a robot hides the wall line, so its ground point sits just below the drawn edge
            rd = rd[[cv2.pointPolygonTest(poly, (float(x), float(y)), True) > (-NEAR_WALL_PX if y > 700 else -5) for x, y in zip(rd.cx, rd.gy)]]
        else:
            poly = np.float32(field_px).reshape(-1, 1, 2)
            rd = rd[[cv2.pointPolygonTest(poly, (float(x), float(y)), True) > (-80 if y > 700 else -20) for x, y in zip(rd.cx, rd.gy)]]
    by = {f: g for f, g in rd.groupby("frame")}
    clamp_poly = None
    if floor_px or field_px is not None:   # estimates may not leave the (slightly widened near the camera) floor outline
        clamp_poly = cv2.convexHull(np.float32(floor_px if floor_px else field_px).reshape(-1, 1, 2))
    cap = None
    if video is not None:
        cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fmh = None
    slots, rows, nid, prev = [], [], 0, None
    cur_hives = []
    for f in range(n_frames):
        gray = None
        if cap is not None:
            ok, img = cap.read()
            if ok:
                gray = cv2.cvtColor(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)), cv2.COLOR_BGR2GRAY)
                if fmh is None:
                    fmh = np.zeros_like(gray)
                    poly = np.float32(field_px) / 2; top = poly.copy(); top[:, 1] -= 60
                    cv2.fillPoly(fmh, [cv2.convexHull(np.vstack([poly, top])).astype(np.int32)], 255)
        for s in slots:
            s.predict()
            s.flow = None
            if gray is not None and prev is not None:
                s.flow, s.pts = _flow_step(prev, gray, getattr(s, "pts", None))
                if s.flow is None:
                    s.pts = None
        g = by.get(f)
        dets = [] if g is None else list(zip(g.cx, g.gy, g[["x1", "y1", "x2", "y2"]].to_numpy(), g.alliance, g.conf))
        # hives hang down over far-side robots: find them by colour and cut detection boxes at the hive's
        # bottom edge, so a robot under/behind a hive isn't merged into one giant "hive" blob
        if gray is not None and hive_roi is not None and f % 3 == 0:
            from events.shots import find_hives
            cur_hives = [h for h in find_hives(img, hive_roi)]
        if dets and cur_hives:
            nd = []
            for cx, gy, b, dal, dcf in dets:
                x1, y1, x2, y2 = b
                for hx, hy, hw, hh, _ in cur_hives:
                    if x1 < hx + hw and x2 > hx and y1 < hy + hh:   # overlaps a hive
                        y1 = max(y1, hy + hh)
                if y2 - y1 >= 25:
                    nb = np.array([x1, y1, x2, y2], float)
                    nd.append(((x1 + x2) / 2, y2 - (y2 - y1) * 0.15, nb, dal, dcf))
            dets = nd
        used = set()
        if slots and dets:
            C = np.array([[np.hypot(s.x[0] - d[0], s.x[1] - d[1]) for d in dets] for s in slots])
            for i, j in zip(*linear_sum_assignment(C)):
                sl, d = slots[i], dets[j]
                bw, bh = d[2][2] - d[2][0], d[2][3] - d[2][1]
                if C[i, j] < GATE * (1 + (f - sl.last) / fps):
                    if bw > MAX_W or bh > MAX_H:   # merged blob: keep position from flow, don't snap
                        used.add(j); continue
                    sl.update(d[:2], d[2], f); used.add(j); sl.al, sl.alc = d[3], d[4]
                    if gray is not None and (f % 5 == 0 or getattr(sl, "pts", None) is None or len(sl.pts) < 10):
                        sl.pts = _seed(gray, d[2], fmh)
        for s in slots:
            if s.last != f and s.flow is not None:   # not detected: follow its own pixels
                dx, dy = s.flow
                s.x[0] += dx; s.x[1] += dy; s.x[2:] = (dx, dy)
                if s.box is not None:
                    s.box = np.array(s.box, float) + (dx, dy, dx, dy)
                s.flowing = True
            else:
                s.flowing = False
        for j, d in enumerate(dets):
            if j in used:
                continue
            bw, bh = d[2][2] - d[2][0], d[2][3] - d[2][1]
            if bw > MAX_W or bh > MAX_H:
                continue
            if len(slots) < 4:
                sl = Slot(nid, d[:2], f); sl.box = d[2]; sl.area = bw * bh; nid += 1; sl.al, sl.alc = d[3], d[4]
                sl.pts = _seed(gray, d[2], fmh) if gray is not None else None
                slots.append(sl)
            else:  # re-acquire the slot that has been lost (no detection and no flow) longest
                sl = min(slots, key=lambda s: s.last)
                if (f - sl.last) / fps > 1.0 and not getattr(sl, "flowing", False):
                    sl.x[:2], sl.x[2:] = d[:2], 0; sl.P = np.eye(4) * 50; sl.update(d[:2], d[2], f)
                    sl.al, sl.alc, sl.jump = d[3], d[4], f   # identity breaks here: a different robot may have been taken
                    sl.pts = _seed(gray, d[2], fmh) if gray is not None else None
        for s in slots:
            nn = min([np.hypot(s.x[0] - o.x[0], s.x[1] - o.x[1]) for o in slots if o is not s] or [9999.0])
            rows.append(dict(frame=f, slot=s.id, x=s.x[0], y=s.x[1], seen=s.last == f, flow=bool(getattr(s, "flowing", False)),
                             al=getattr(s, "al", None) if s.last == f else None, alc=float(getattr(s, "alc", 0) or 0) if s.last == f else 0.0,
                             jump=getattr(s, "jump", -1) == f, nn_px=float(nn),
                             coast_s=(f - s.last) / fps, lost=False, est=s.last != f,
                             pos_conf=1.0 if s.last == f else (0.6 if getattr(s, "flowing", False) else float(max(0.05, 0.5 * np.exp(-((f - s.last) / fps) / 3.0)))),
                             box=None if s.box is None else tuple(np.asarray(s.box, float))))
        prev = gray
    df = pd.DataFrame(rows)
    if clamp_poly is not None and CLAMP and len(df):
        # estimated rows only (the filter state is untouched so association/identity are unchanged): keep them on the
        # field (velocity already decays x0.9/frame, so no teleports)
        m = (~df.seen) & (~df.flow)
        for i in np.flatnonzero(m.to_numpy()):
            df.iat[i, df.columns.get_loc("x")], df.iat[i, df.columns.get_loc("y")] = clamp_to_poly(np.array([df.x.iat[i], df.y.iat[i]]), clamp_poly)
    return df


def first_seen(tr):
    """{team: first frame a slot carrying that team was actually detected}. Teams never seen are absent."""
    d = tr[tr.seen & (tr.team != "?")]
    return d.groupby("team").frame.min().to_dict()


def patch_export(run, tr, fps, teams):
    """Rewrite export/robot_track.csv: before a team's first confident sighting it is `lost` (state='lost', no
    position, lost=True); from then on it is never lost (seen / motion / estimated, with pos_conf)."""
    p = Path(run) / "export" / "robot_track.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    # frames before the first slot existed have no rows at all: add them as lost rows for every team
    f0 = int(t.frame.min())
    if f0 > 0:
        from reports.match_export import period
        r0 = t.sort_values("frame").iloc[0]
        pad = []
        for tm, d in t.groupby("team"):
            fr = np.arange(0, f0)
            cl = (r0.clip_t + (fr - f0) / fps).round(3); mt = (r0.match_t + (fr - f0) / fps).round(3)
            pad.append(pd.DataFrame(dict(match=d.match.iloc[0], team=tm, alliance=d.alliance.iloc[0], frame=fr, clip_t=cl,
                                         match_t=mt, period=period(mt), state="lost")))
        t = pd.concat(pad + [t], ignore_index=True).sort_values(["team", "frame"]).reset_index(drop=True)
    fs = first_seen(tr)
    t["lost"] = [bool(f < fs.get(_t, 10**9)) for _t, f in zip(t.team, t.frame)]
    st = t.state.map({"seen": 1.0, "motion": 0.6}).fillna(0.3)
    t["pos_conf"] = np.where(t.lost, 0.0, st).round(2)
    t["estimated"] = (~t.lost) & (t.state != "seen")
    for c in ("field_x_in", "field_y_in", "img_x", "img_y", "fx_raw", "fy_raw"):
        t.loc[t.lost, c] = np.nan
    t.loc[t.lost, "state"] = "lost"
    # teams never sighted at all: one all-lost row per frame so the 4-robot table stays complete
    frames = np.sort(t.frame.unique())
    extra = []
    for tm in teams:
        if not (t.team.astype(str) == str(tm)).any() and len(frames):
            extra.append(pd.DataFrame(dict(match=t.match.iloc[0], team=tm, frame=frames, lost=True, state="lost", pos_conf=0.0, estimated=False)))
    if extra:
        t = pd.concat([t] + extra, ignore_index=True)
    t.to_csv(p, index=False)
    ap = Path(run) / "export" / "auto_paths.csv"
    if ap.exists() and "period" in t:
        t[t.period == "auto"].to_csv(ap, index=False)


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def match_plate(txt, teams):
    """OCR text -> one of this match's 4 teams, or None. Only 4 candidates, so partial/misread plates are fine
    when unambiguous: a >=3-digit piece found in exactly one team number, a read containing a team number,
    or a 4+ digit read within edit distance 2 of one team and >= 2 further from all others
    (Q02: plate 30781 is read as '38731' over and over)."""
    if len(txt) < 3:
        return None
    ts = [str(t) for t in teams]
    hit = [t for t in ts if t in txt]                    # e.g. '423334' contains 23334
    if len(hit) == 1:
        return teams[ts.index(hit[0])]
    sub = [t for t in ts if txt in t]                    # e.g. '0405' in 30405
    if len(sub) == 1:
        return teams[ts.index(sub[0])]
    if len(txt) >= 4:
        d = sorted((_lev(txt, t), i) for i, t in enumerate(ts))
        if d[0][0] <= (2 if len(txt) >= 5 else 1) and (len(d) < 2 or d[1][0] >= d[0][0] + 2):
            return teams[d[0][1]]
    return None


def appearance(img, box):
    """Colour fingerprint of a robot: HSV histogram (8 hue x 4 sat x 4 val) of the box's inner 70%, L1-normalised."""
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    c = img[max(0, y1 + int(h * .15)):max(0, y2 - int(h * .15)), max(0, x1 + int(w * .15)):max(0, x2 - int(w * .15))]
    if c.size < 300:
        return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return (hist / max(hist.sum(), 1)).astype(np.float32)


def read_plates(video, start, n, tr, fps, teams, fmask=None, hive_roi=None, score_boxes=None, scores_out=None, reads_out=None,
                app_out=None):
    """score_boxes: {name: [x,y,w,h]} (red, blue scores; red_hive, blue_hive ball counts); if given, a dict
    of overlay reads {frame, name: int|None} is appended to scores_out every ~0.5 s."""
    from events.shots import yellow_balls, find_hives, read_score
    balls, hives_f = [], {}
    import easyocr
    rd = easyocr.Reader(["en"], gpu=True, verbose=False)
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    votes = {}
    by = {f: g for f, g in tr[tr.seen].groupby("frame")}
    for f in range(n):
        ok, img = cap.read()
        if not ok:
            break
        if fmask is not None:
            if not hasattr(read_plates, "_m"):
                read_plates._m = cv2.resize(fmask, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
            balls.append(yellow_balls(img, read_plates._m))
        if hive_roi is not None and f % 3 == 0:
            hives_f[f] = find_hives(img, hive_roi)
        if score_boxes is not None and scores_out is not None and f % max(1, round(fps / 2)) == 0:
            scores_out.append(dict(frame=f, **{k: read_score(img, b, rd, dark=k.endswith("_hive")) for k, b in score_boxes.items()}))
        if f % OCR_EVERY or f not in by:
            continue
        for _, r in by[f].iterrows():
            if app_out is not None:
                ap_ = appearance(img, r.box)
                if ap_ is not None:
                    app_out.append((f, int(r.slot), ap_))
            x1, y1, x2, y2 = [int(v) for v in r.box]
            crop = img[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            for _, txt, conf in rd.readtext(crop, allowlist="0123456789", text_threshold=0.5, low_text=0.3):
                t = match_plate(txt, teams) if conf > 0.15 else None
                if t is not None:
                    votes.setdefault(int(r.slot), {}).setdefault(t, 0)
                    votes[int(r.slot)][t] += conf
                    if reads_out is not None:
                        reads_out.append((f, int(r.slot), t, float(conf)))
    return votes, balls, hives_f


def assign(votes, slot_ids, teams):
    C = np.zeros((len(slot_ids), len(teams)))
    for i, s in enumerate(slot_ids):
        for j, t in enumerate(teams):
            C[i, j] = -votes.get(s, {}).get(t, 0)
    ri, ci = linear_sum_assignment(C)
    return {slot_ids[i]: (teams[j], -C[i, j]) for i, j in zip(ri, ci)}


def field_base(S=720):
    """Top-down BioBuzz field image (assets/biobuzz_field.png); camera side at the bottom."""
    img = cv2.imread(str(Path(__file__).resolve().parents[1] / "assets" / "biobuzz_field.png"))
    return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)


def render(video, start, n, tr, bd, team_of, alliance, out, fps, Hm=None, shots=None, hive_at=None, match_start=0.0, sess=None):
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    W, H = 1280, 720
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W + H, H + 230))
    base = field_base(H); k = H / 144; ftrail = {}
    by = {f: g for f, g in tr.groupby("frame")}
    bb = {f: g for f, g in bd.groupby("frame")} if len(bd) else {}
    trail = {}
    # cumulative distance per team for the live panel
    g = cv2.perspectiveTransform(tr[["x", "y"]].to_numpy(np.float32)[None], Hm)[0]
    tt = tr.assign(gx=g[:, 0], gy=g[:, 1]).sort_values(["team", "frame"])
    for c in ("gx", "gy"):
        tt[c] = tt.groupby("team")[c].transform(lambda v: v.rolling(15, center=True, min_periods=1).median())
    st = np.hypot(tt.groupby("team").gx.diff(), tt.groupby("team").gy.diff()).fillna(0)
    tt["dist"] = st.where(st < 20, 0).groupby(tt.team).cumsum()
    tt["spread"] = np.hypot(tt.gx - tt.groupby("team").gx.transform("first"), tt.gy - tt.groupby("team").gy.transform("first"))
    tt["spread"] = tt.groupby("team").spread.cummax()
    live = {(r.team, r.frame): (r.dist, r.spread) for r in tt.itertuples()}
    for f in range(n):
        ok, img = cap.read()
        if not ok:
            break
        for _, b in bb.get(f, pd.DataFrame()).iterrows():
            cv2.circle(img, (int((b.x1 + b.x2) / 2), int((b.y1 + b.y2) / 2)), 9, (0, 255, 255), 2)
        for _, r in by.get(f, pd.DataFrame()).iterrows():
            team, conf = r.team, getattr(r, "team_conf", 0)
            col = (60, 60, 255) if alliance.get(team) == "red" else (255, 150, 40)
            p = (int(r.x), int(r.y))
            trail.setdefault(r.slot, []).append(p); trail[r.slot] = trail[r.slot][-45:]
            cv2.polylines(img, [np.array(trail[r.slot])], False, col, 2)
            if r.seen and r.box is not None:
                x1, y1, x2, y2 = [int(v) for v in r.box]
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 3); lab = f"{team}"
            elif r.flow and r.box is not None:   # covered/merged: following its own motion
                x1, y1, x2, y2 = [int(v) for v in r.box]
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 1); lab = f"{team} (motion)"
            else:  # estimated: uncertainty circle grows while coasting
                cv2.circle(img, p, int(min(160, 30 + 40 * r.coast_s)), col, 2, cv2.LINE_4)
                lab = f"{team} est {r.coast_s:.1f}s"
            cv2.circle(img, p, 6, col, -1)
            cv2.putText(img, lab, (p[0] - 40, p[1] + 30), 0, 0.9, (0, 0, 0), 5)
            cv2.putText(img, lab, (p[0] - 40, p[1] + 30), 0, 0.9, col, 2)
        cv2.putText(img, f"t={start + f / fps:.1f}s  thick=seen  thin=motion  circle=estimated  yellow=ball", (20, 40), 0, 1, (255, 255, 255), 2)
        if shots is not None and len(shots):
            for _, sh in shots[(shots.f_start <= f) & (shots.f_end + int(fps) >= f)].iterrows():
                pts = [(int(x), int(y)) for ff, x, y in sh.path if ff <= f]
                if not pts:
                    continue
                if bool(sh.get("inferred", False)):   # guessed make: dashed orange, "MAKE? team"
                    oc = (0, 140, 255)
                    for p1, p2 in zip(pts, pts[1:]):
                        L = max(1, int(np.hypot(p2[0] - p1[0], p2[1] - p1[1]) // 12))
                        for q in range(0, L, 2):
                            a1 = (int(p1[0] + (p2[0] - p1[0]) * q / L), int(p1[1] + (p2[1] - p1[1]) * q / L))
                            a2 = (int(p1[0] + (p2[0] - p1[0]) * (q + 1) / L), int(p1[1] + (p2[1] - p1[1]) * (q + 1) / L))
                            cv2.line(img, a1, a2, oc, 3)
                    for q in range(0, 360, 40):
                        cv2.ellipse(img, pts[-1], (16, 16), 0, q, q + 20, oc, 4)
                    src = " (score)" if sh.get("source") == "score" else ""
                    lab = f"MAKE? {sh.team} {sh.confidence:.0%}{src}"
                    cv2.putText(img, lab, (pts[-1][0] + 20, pts[-1][1]), 0, 1, (0, 0, 0), 6)
                    cv2.putText(img, lab, (pts[-1][0] + 20, pts[-1][1]), 0, 1, oc, 3)
                    continue
                landed = f >= sh.f_end
                apex_f = min(sh.path, key=lambda q: q[2])[0]
                col = (0, 220, 0) if (sh.made and f >= apex_f) else (0, 0, 255)
                cv2.polylines(img, [np.array(pts)], False, col, 3)
                cv2.circle(img, pts[-1], 16, col, 4)
                if landed:
                    cv2.putText(img, ("MAKE " if sh.made else "MISS ") + str(sh.team), (pts[-1][0] + 20, pts[-1][1]), 0, 1, col, 3)
                elif f == sh.f_start or f - sh.f_start < 8:
                    cv2.putText(img, f"SHOT {sh.team} still {sh.still_s:.1f}s", (pts[0][0] - 60, pts[0][1] + 40), 0, .9, (0, 0, 255), 3)
        # live stats panel
        mt = start + f / fps - match_start
        per = "AUTO" if mt < 30 else ("TRANSITION" if mt < 38 else ("TELEOP" if mt <= 158 else "POST"))
        bar = np.zeros((230, 2000, 3), np.uint8); y0 = 36
        cv2.putText(bar, f"match t {mt:5.1f}s  {per}", (20, y0), 0, 1.0, (0, 255, 255), 2)
        cv2.putText(bar, "team   shot make(+?) miss  acc  still  dist(in)  status    spinup burst  total", (20, y0 + 36), 0, 1.0, (255, 255, 255), 2)
        for i, t in enumerate(alliance):
            d = shots[(shots.team == t) & (shots.f_end <= f)] if shots is not None and len(shots) else pd.DataFrame(columns=["made", "still_s"])
            mk = int(d.made.sum()) if len(d) else 0
            ni = int(d.inferred.sum()) if len(d) and "inferred" in d else 0
            mks = f"{mk}(+{ni}?)" if ni else f"{mk}"
            acc = f"{100 * mk / len(d):3.0f}%" if len(d) else "  - "
            stl = f"{d.still_s.median():4.1f}s" if len(d) else "   - "
            dist, spread = live.get((t, f), (0, 0))
            status = "NO MOVE?" if (f > 10 * fps and spread < 12) else "moving"
            c2 = (80, 80, 255) if alliance[t] == "red" else (255, 160, 60)
            se = sess[(sess.team == t) & (sess.f_move <= f)] if sess is not None and len(sess) else pd.DataFrame()
            sx = (f"{se.spinup_s.mean():5.1f}s {se.burst_s.mean():5.1f}s {se.total_s.mean():5.1f}s" if len(se) else "    -      -      -")
            cur = sess[(sess.team == t) & (sess.f_still <= f) & (sess.f_move >= f)] if sess is not None and len(sess) else pd.DataFrame()
            if len(cur):
                sx += f"  SHOOTING {(f - cur.f_still.iloc[0]) / fps:.1f}s"
            cv2.putText(bar, f"{t} {len(d):>4} {mks:>8} {len(d) - mk:>4}  {acc} {stl} {dist:7.0f}   {status:8s}  {sx}",
                        (20, y0 + 36 * (i + 2)), 0, 1.0, c2, 2)
        if hive_at is not None:
            for hx, hy, hw, hh, hc in hive_at(f):
                cv2.rectangle(img, (hx, hy), (hx + hw, hy + hh), (255, 255, 255), 1)
        fm = base.copy()
        for _, r in by.get(f, pd.DataFrame()).iterrows():
            team = r.team
            col = (60, 60, 255) if alliance.get(team) == "red" else (255, 150, 40)
            gx, gy = cv2.perspectiveTransform(np.array([[[r.x, r.y]]], np.float32), Hm)[0, 0]
            gx, gy = float(np.clip(gx, 6, 138)), float(np.clip(gy, 6, 138))
            q = (int(gx * k), int((144 - gy) * k))
            ftrail.setdefault(r.slot, []).append(q); ftrail[r.slot] = ftrail[r.slot][-90:]
            cv2.polylines(fm, [np.array(ftrail[r.slot])], False, col, 2)
            if r.seen:
                cv2.rectangle(fm, (q[0] - 18, q[1] - 18), (q[0] + 18, q[1] + 18), col, -1)
            else:
                cv2.rectangle(fm, (q[0] - 18, q[1] - 18), (q[0] + 18, q[1] + 18), col, 2)
            cv2.putText(fm, str(team), (q[0] - 26, q[1] - 24), 0, .6, (255, 255, 255), 2)
        for _, b in bb.get(f, pd.DataFrame()).iterrows():
            gx, gy = cv2.perspectiveTransform(np.array([[[(b.x1 + b.x2) / 2, b.y2]]], np.float32), Hm)[0, 0]
            if 0 <= gx <= 144 and 0 <= gy <= 144:
                cv2.circle(fm, (int(gx * k), int((144 - gy) * k)), 4, (0, 230, 255), -1)
        cv2.putText(fm, "filled = seen, outline = estimated", (10, H - 12), 0, .55, (255, 255, 255), 1)
        vw.write(np.vstack([np.hstack([cv2.resize(img, (W, H)), fm]), bar]))
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--broadcast", required=True)
    ap.add_argument("--start", type=float, required=True); ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    import yaml
    bc = yaml.safe_load(open(a.broadcast))
    run = Path(a.run); meta = json.load(open(run / "match_meta.json"))
    alliance = {t: al for al, ts in meta["teams"].items() for t in ts}
    teams = list(alliance)
    fps = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS) or 30
    n = int(a.duration * fps)
    rd = pd.read_parquet(run / "robot_dets.parquet")
    bd = pd.read_parquet(run / "ball_dets.parquet")
    hb = hive_mask_boxes(bc)
    hx0 = min(b[0] for b in hb) - 200; hx1 = max(b[0] + b[2] for b in hb) + 200; hy1 = max(b[1] + b[3] for b in hb) + 220
    hive_roi = (hx0, 0, hx1 - hx0, hy1)
    tr = track(rd, fps, n, hb, a.video, a.start, bc["calibration"]["image_points"],
               [tuple(b) for b in bc.get("static_exclude", [])], bc.get("floor_polygon"), hive_roi)
    from events.shots import flight_mask, link, find_shots, stats
    cal0 = bc["calibration"]
    fmask = flight_mask((1080, 1920), cal0["image_points"], hive_mask_boxes(bc))
    hb = hive_mask_boxes(bc)
    hx0 = min(b[0] for b in hb) - 200; hy0 = 0; hx1 = max(b[0] + b[2] for b in hb) + 200; hy1 = max(b[1] + b[3] for b in hb) + 220
    ov = bc.get("overlay") or {}
    from events.shots import OVERLAY_DEFAULTS
    score_boxes = None
    if "red_score" in ov and "blue_score" in ov:   # hive-count boxes: config overlay.red_hive/blue_hive, else S1 defaults
        score_boxes = {"red": ov["red_score"], "blue": ov["blue_score"],
                       "red_hive": ov.get("red_hive", OVERLAY_DEFAULTS["red_hive"]),
                       "blue_hive": ov.get("blue_hive", OVERLAY_DEFAULTS["blue_hive"])}
    raw_scores, reads, apps = [], [], []
    votes, balls, hives_f = read_plates(a.video, a.start, n, tr, fps, teams, fmask, (hx0, hy0, hx1 - hx0, hy1 - hy0),
                                        score_boxes, raw_scores, reads, apps)
    if apps:
        np.save(run / "appearance.npy", np.stack([a_[2] for a_ in apps]))
        pd.DataFrame([(a_[0], a_[1]) for a_ in apps], columns=["frame", "slot"]).to_parquet(run / "appearance_index.parquet")
    pd.DataFrame(reads, columns=["frame", "slot", "team", "conf"]).to_parquet(run / "plate_reads.parquet")
    tr.assign(box=tr.box.map(lambda b: None if b is None else list(b))).to_parquet(run / "slot_tracks_raw.parquet")
    hive_at = lambda f: hives_f.get(f - f % 3, [])
    team_of = assign(votes, sorted(tr.slot.unique()), teams)
    print("plate votes:", {s: {t: round(v, 1) for t, v in d.items()} for s, d in votes.items()})
    print("slot -> team:", team_of)
    from track.seg_identity import identify   # time-segmented identity (plates + alliance colour)
    app = None
    if apps:
        app = (pd.DataFrame([(a_[0], a_[1]) for a_ in apps], columns=["frame", "slot"]), np.stack([a_[2] for a_ in apps]))
    tr = identify(tr, pd.DataFrame(reads, columns=["frame", "slot", "team", "conf"]), alliance, fps, app=app)
    tr.drop(columns="box").to_parquet(run / "slot_tracks.parquet")
    cal = bc["calibration"]
    from calib.field_map import load_H   # uses calibration.H from calib.field_mask if the user marked the floor
    Hm = np.asarray(load_H(bc), np.float64)
    tracks = link(balls)
    pd.DataFrame([(i, *p) for i, t in enumerate(tracks) for p in t], columns=["trk", "frame", "x", "y"]).to_parquet(run / "ball_tracks.parquet")
    pd.DataFrame([dict(frame=f, hives=json.dumps([[int(v) for v in h[:4]] + [h[4]] for h in hv])) for f, hv in hives_f.items()]).to_parquet(run / "hives.parquet")
    shots = find_shots(tracks, tr, hive_mask_boxes(bc), Hm, fps, hive_at)
    from events.shots import shooting_sessions, infer_occluded, smooth_scores, score_crosscheck
    n_obs = (len(shots), int(shots.made.sum()) if len(shots) else 0)
    # balls that vanish at the back of a hive (guess = made_inferred), then the score bar cross-check
    sess = shooting_sessions(shots, tr, Hm, fps)
    shots = infer_occluded(tracks, shots, tr, hive_mask_boxes(bc), fps, hive_at, sess)
    sess = shooting_sessions(shots, tr, Hm, fps)
    if raw_scores:
        sc = smooth_scores(raw_scores, fps)
        pd.DataFrame(raw_scores).add_suffix("_raw").rename(columns={"frame_raw": "frame"}).merge(sc, on="frame").to_csv(run / "score_series.csv", index=False)
        shots, steps = score_crosscheck(sc, shots, tr, alliance, fps, sess, hive_mask_boxes(bc))
        steps.to_csv(run / "score_steps.csv", index=False)
        if len(steps):
            g = steps.groupby("alliance")[["balls", "detected_makes", "inferred_added"]].sum()
            print("score bar steps vs makes:\n" + g.to_string())
        sess = shooting_sessions(shots, tr, Hm, fps)
    print(f"shots observed {n_obs[0]} (makes {n_obs[1]}) -> with inference {len(shots)} "
          f"(makes {int(shots.made.sum()) if len(shots) else 0}, inferred {int(shots.inferred.sum()) if len(shots) else 0})")
    shots.drop(columns="path").to_csv(run / "shots.csv", index=False) if len(shots) else None
    sess.to_csv(run / "shooting_sessions.csv", index=False)
    if len(sess):
        print(sess.groupby("team")[["spinup_s", "burst_s", "total_s", "shots"]].mean().round(2).to_string())
    st = stats(shots, teams); st.to_csv(run / "shot_stats.csv", index=False); print(st.to_string(index=False))
    from reports.match_export import export
    try:   # the shared scouting workbook may be open/being written by another run; don't lose the render
        summ = export(run, meta["match_id"], tr, shots, alliance, Hm, fps, a.start, meta.get("match_start_in_clip_s", 0.0),
                      Path(__file__).resolve().parents[1] / "assets" / "biobuzz_field.png", sess=sess)
        print(summ.to_string(index=False))
    except Exception as e:
        print("export failed:", repr(e))
    try:
        patch_export(run, tr, fps, teams)
    except Exception as e:
        print("patch_export failed:", repr(e))
    if not a.no_render:
        (run / "review").mkdir(exist_ok=True)
        render(a.video, a.start, n, tr, bd, team_of, alliance, run / "review" / "slots.mp4", fps, Hm, shots,
               hive_at=hive_at, sess=sess, match_start=meta.get("match_start_in_clip_s", 0.0))
    print("seen frac per slot:", tr.groupby("team").seen.mean().round(2).to_dict())


if __name__ == "__main__":
    main()
