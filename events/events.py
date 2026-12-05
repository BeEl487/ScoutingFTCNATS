"""Event detection (intake / shot / make / miss / volley) from ball tracks and robot boxes."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLS = ["event_id", "frame", "t", "type", "team", "alliance", "ball_track", "fx", "fy", "value",
        "conf", "related_event", "stop_frame", "volley_id"]


def _empty():
    return pd.DataFrame({c: pd.Series(dtype=float) for c in COLS}).astype(
        {"event_id": int, "frame": int, "t": float, "type": object, "team": int, "alliance": object,
         "ball_track": int, "related_event": int, "stop_frame": int, "volley_id": int})


def _proj(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[:2] / p[2]


def _goal_px(H, goal):
    """Image position of the goal opening (ground point shifted up by its height)."""
    x, y = goal["x"], goal["y"]
    g = _proj(H, x, y)
    ppi = float(np.linalg.norm(_proj(H, x + 1, y) - g))
    return np.array([g[0], g[1] - goal.get("height_in", 0) * ppi]), ppi


def _nearest(frames, f):
    i = np.searchsorted(frames, f)
    cands = [j for j in (i - 1, i) if 0 <= j < len(frames)]
    return min(cands, key=lambda j: abs(frames[j] - f)) if cands else None


def detect_events(tables, identity, positions, game_cfg, fps):
    bd, rd = tables.get("ball_dets"), tables.get("robot_dets")
    if bd is None or rd is None or not len(bd) or not len(rd) or identity is None or not len(identity):
        return _empty()
    ec = game_cfg.get("events", {})
    imarg = ec.get("intake_margin_px", 25)
    lmarg = ec.get("launch_margin_px", 25)
    lspeed = ec.get("launch_speed_px_s", 250)
    stop_v = ec.get("robot_stop_speed_in_s", 8)
    vgap = ec.get("volley_gap_s", 1.5)
    occ = ec.get("occlusion_cancel_s", 1.5)
    goals = game_cfg.get("goals", {})
    pts_unit = (game_cfg.get("points", {}).get("cell") or {}).get("teleop", 2)

    idt = identity[(~identity.dropped) & (identity.team >= 0)].set_index("tracklet")
    r = rd[(rd.tracklet >= 0) & rd.tracklet.isin(idt.index)].copy()
    if not len(r):
        return _empty()
    r["team"] = r.tracklet.map(idt.team).astype(int)
    r["idc"] = r.tracklet.map(idt.conf)
    rob = {f: g for f, g in r.groupby("frame")}
    rob_frames = np.array(sorted(rob))

    frames_t = tables.get("frames")
    Hs = {}
    if frames_t is not None and len(frames_t) and "H_f2i" in frames_t:
        for f, h in zip(frames_t.frame, frames_t.H_f2i):
            if h is not None and not (isinstance(h, float) and np.isnan(h)) and len(h) == 9:
                Hs[int(f)] = np.asarray(h, float).reshape(3, 3)
    H_frames = np.array(sorted(Hs))

    def H_at(f):
        if not len(H_frames):
            return None
        return Hs[int(H_frames[_nearest(H_frames, f)])]

    def robots_near(f, tol=3):
        j = _nearest(rob_frames, f)
        if j is None or abs(rob_frames[j] - f) > tol:
            return None
        return rob[rob_frames[j]]

    def find_robot(f, cx, cy, margin, tol=3):
        g = robots_near(f, tol)
        if g is None:
            return None, None
        best, bd_ = None, 1e18
        for x in g.itertuples():
            dx = max(x.x1 - cx, 0, cx - x.x2)
            dy = max(x.y1 - cy, 0, cy - x.y2)
            dist = np.hypot(dx, dy)
            if dist <= margin and dist < bd_:
                best, bd_ = x, dist
        return best, bd_

    bd = bd[bd.track >= 0].sort_values("frame")
    last_frame = int(bd.frame.max()) if len(bd) else 0
    tracks = {}
    for tid, g in bd.groupby("track"):
        if len(g) < 2:
            continue
        k = min(len(g), 5)
        gg = g.iloc[:k]
        dtv = max((gg.frame.iloc[-1] - gg.frame.iloc[0]) / fps, 1e-6)
        v0 = np.array([gg.cx.iloc[-1] - gg.cx.iloc[0], gg.cy.iloc[-1] - gg.cy.iloc[0]]) / dtv
        tracks[int(tid)] = dict(g=g, f0=int(g.frame.iloc[0]), f1=int(g.frame.iloc[-1]),
                                p0=(g.cx.iloc[0], g.cy.iloc[0]), p1=(g.cx.iloc[-1], g.cy.iloc[-1]),
                                v0=v0, speed0=float(np.hypot(*v0)))

    raw = []  # dicts with key
    consumed_slow = set()

    # intakes (track deaths at robot)
    for tid, tr in tracks.items():
        if tr["f1"] >= last_frame - 1:
            continue
        rb, dist = find_robot(tr["f1"], tr["p1"][0], tr["p1"][1], imarg)
        if rb is None:
            continue
        cancelled = False
        for tid2, t2 in tracks.items():
            if tid2 == tid or not (0 < t2["f0"] - tr["f1"] <= occ * fps):
                continue
            if t2["speed0"] >= lspeed:
                continue
            near_ball = np.hypot(t2["p0"][0] - tr["p1"][0], t2["p0"][1] - tr["p1"][1]) <= max(60, 2 * imarg + 30)
            rb2, _ = find_robot(t2["f0"], t2["p0"][0], t2["p0"][1], imarg)
            if near_ball and rb2 is not None and rb2.team == rb.team:
                cancelled = True
                consumed_slow.add(tid2)
                break
        conf = float(np.clip(0.9 - 0.4 * dist / max(imarg, 1), 0.3, 0.95) * (0.5 + 0.5 * rb.idc))
        raw.append(dict(key=f"i{tid}", frame=tr["f1"], type="intake_cancelled" if cancelled else "intake",
                        team=rb.team, alliance=rb.alliance, ball_track=tid, fx=rb.fx, fy=rb.fy,
                        value=np.nan, conf=conf * (0.6 if cancelled else 1.0)))

    # shots (track births at robot, fast, heading to own goal)
    shots = []
    for tid, tr in tracks.items():
        if tid in consumed_slow or tr["speed0"] < lspeed:
            continue
        rb, dist = find_robot(tr["f0"], tr["p0"][0], tr["p0"][1], lmarg)
        if rb is None:
            continue
        H = H_at(tr["f0"])
        goal = goals.get(rb.alliance)
        conf = 0.6
        if H is not None and goal is not None:
            gp, _ = _goal_px(H, goal)
            to_goal = gp - np.array(tr["p0"])
            cosang = float(tr["v0"] @ to_goal / (np.linalg.norm(tr["v0"]) * np.linalg.norm(to_goal) + 1e-9))
            if cosang < 0.5:
                continue
            conf = 0.5 + 0.4 * cosang
        shots.append(dict(tid=tid, tr=tr, rb=rb, conf=conf * (0.5 + 0.5 * rb.idc)))

    # robot stationary window before release
    pos = positions if positions is not None else pd.DataFrame()
    pos_by_team = {t: g.sort_values("frame") for t, g in pos.groupby("team")} if len(pos) else {}
    shots.sort(key=lambda s: s["tr"]["f0"])
    last_shot_f = {}
    vol_id, last_f, vol_members = {}, {}, {}
    n_vol = 0
    for s in shots:
        rb, f0 = s["rb"], s["tr"]["f0"]
        stop_f = f0
        pg = pos_by_team.get(rb.team)
        if pg is not None and len(pg):
            win = pg[(pg.frame <= f0) & (pg.frame >= f0 - int(10 * fps))]
            ref = win[win.frame == win.frame.max()] if len(win) else None
            if ref is not None and len(ref):
                x0, y0 = ref.fx.iloc[0], ref.fy.iloc[0]
                for row in win.iloc[::-1].itertuples():
                    if row.speed < stop_v and np.hypot(row.fx - x0, row.fy - y0) < 6.0:
                        stop_f = int(row.frame)
                    else:
                        break
        prev = last_shot_f.get(rb.team)
        if prev is not None and f0 - prev <= vgap * fps:
            stop_f = max(stop_f, prev)
            vid = vol_id[rb.team]
        else:
            n_vol += 1
            vid = n_vol
            vol_id[rb.team] = vid
            vol_members[vid] = []
        last_shot_f[rb.team] = f0
        s["stop_f"], s["vid"] = stop_f, vid
        key = f"s{s['tid']}"
        s["key"] = key
        vol_members[vid].append(key)
        raw.append(dict(key=key, frame=f0, type="shot", team=rb.team, alliance=rb.alliance, ball_track=s["tid"],
                        fx=rb.fx, fy=rb.fy, value=(f0 - stop_f) / fps, conf=s["conf"], stop_frame=stop_f,
                        volley_id=vid))
    for vid, members in vol_members.items():
        first = next(x for x in raw if x["key"] == members[0])
        raw.append(dict(key=f"v{vid}", frame=first["frame"], type="volley", team=first["team"],
                        alliance=first["alliance"], ball_track=-1, fx=first["fx"], fy=first["fy"],
                        value=float(len(members)), conf=first["conf"], related=members[0], volley_id=vid))

    # make / miss
    ov = tables.get("overlay")
    incs = {"red": [], "blue": []}
    has_ov = {"red": False, "blue": False}
    if ov is not None and len(ov):
        ov = ov.sort_values("frame")
        for al in ("red", "blue"):
            col = f"{al}_score"
            if col not in ov:
                continue
            s_ = ov[["frame", col]].dropna()
            if len(s_):
                has_ov[al] = True
            prev = None
            for fr, sc in zip(s_.frame, s_[col]):
                if prev is not None and sc > prev:
                    incs[al].append([int(fr), float(sc - prev)])
                prev = sc
    ov_frames = np.array(sorted(ov.frame)) if ov is not None and len(ov) else np.array([])
    assigned = {}
    win = 3.0
    for al in ("red", "blue"):
        al_shots = [s for s in shots if s["rb"].alliance == al]
        for fr, d in incs[al]:
            cands = [s for s in al_shots if s["key"] not in assigned and -0.3 * fps <= fr - s["tr"]["f0"] <= win * fps]
            n_mk = max(1, int(round(d / pts_unit)))
            for s in cands[:n_mk]:
                assigned[s["key"]] = (fr, d / min(n_mk, len(cands)))
    for s in shots:
        rb, tr = s["rb"], s["tr"]
        goal = goals.get(rb.alliance)
        ball_ends_at_goal = False
        if goal is not None:
            Hl = H_at(tr["f1"])
            if Hl is not None:
                gp, ppi = _goal_px(Hl, goal)
                rad = goal.get("radius_px_per_ppi", 9) * ppi
                ball_ends_at_goal = np.hypot(tr["p1"][0] - gp[0], tr["p1"][1] - gp[1]) <= rad
        ov_near = False
        if len(ov_frames):
            ov_near = bool(((ov_frames >= tr["f0"]) & (ov_frames <= tr["f0"] + win * fps)).any()) and has_ov[rb.alliance]
        base = dict(team=rb.team, alliance=rb.alliance, ball_track=s["tid"], fx=rb.fx, fy=rb.fy,
                    related=s["key"])
        if s["key"] in assigned:
            fr, val = assigned[s["key"]]
            conf = 0.95 if ball_ends_at_goal else 0.85
            raw.append(dict(base, key="m" + s["key"], frame=fr, type="make", value=float(val), conf=conf * s["conf"] ** 0.5))
        elif ov_near:
            raw.append(dict(base, key="x" + s["key"], frame=tr["f1"], type="miss", value=0.0,
                            conf=(0.5 if ball_ends_at_goal else 0.8) * s["conf"] ** 0.5))
        elif ball_ends_at_goal:
            raw.append(dict(base, key="m" + s["key"], frame=tr["f1"], type="make", value=float(pts_unit),
                            conf=0.5 * s["conf"] ** 0.5))
        else:
            raw.append(dict(base, key="x" + s["key"], frame=tr["f1"], type="miss", value=0.0,
                            conf=0.4 * s["conf"] ** 0.5))

    if not raw:
        return _empty()
    raw.sort(key=lambda e: (e["frame"], {"intake": 0, "intake_cancelled": 0, "shot": 1}.get(e["type"], 2)))
    for i, e in enumerate(raw):
        e["event_id"] = i
    ids = {e["key"]: e["event_id"] for e in raw}
    rows = []
    for e in raw:
        rows.append(dict(event_id=e["event_id"], frame=int(e["frame"]), t=e["frame"] / fps, type=e["type"],
                         team=int(e["team"]), alliance=e["alliance"], ball_track=int(e["ball_track"]),
                         fx=e.get("fx", np.nan), fy=e.get("fy", np.nan), value=e.get("value", np.nan),
                         conf=float(np.clip(e["conf"], 0, 1)), related_event=ids.get(e.get("related"), -1),
                         stop_frame=int(e.get("stop_frame", -1)), volley_id=int(e.get("volley_id", -1))))
    return pd.DataFrame(rows, columns=COLS)
