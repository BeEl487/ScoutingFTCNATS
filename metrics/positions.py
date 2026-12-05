"""Per-team robot_positions table built from robot_dets + identity."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLS = ["frame", "t", "team", "alliance", "fx", "fy", "vx", "vy", "speed", "observed", "id_conf", "held"]


def _empty():
    return pd.DataFrame({"frame": pd.Series(dtype=int), "t": pd.Series(dtype=float),
                         "team": pd.Series(dtype=int), "alliance": pd.Series(dtype=object),
                         "fx": pd.Series(dtype=float), "fy": pd.Series(dtype=float),
                         "vx": pd.Series(dtype=float), "vy": pd.Series(dtype=float),
                         "speed": pd.Series(dtype=float), "observed": pd.Series(dtype=bool),
                         "id_conf": pd.Series(dtype=float), "held": pd.Series(dtype=int)})[COLS]


def build_positions(tables, identity, fps, events=None, max_gap_s=1.0, max_held=3):
    rd = tables.get("robot_dets")
    if rd is None or not len(rd) or identity is None or not len(identity):
        return _empty()
    idt = identity[(~identity.dropped) & (identity.team >= 0)][["tracklet", "team", "conf"]]
    d = rd[(rd.tracklet >= 0) & rd.kf_fx.notna()].merge(idt, on="tracklet", how="inner")
    if not len(d):
        return _empty()
    # robot_dets has its own 'conf' (detection); identity conf was merged with suffix
    if "conf_x" in d:
        d = d.rename(columns={"conf_x": "det_conf", "conf_y": "id_conf"})
    else:
        d = d.rename(columns={"conf": "id_conf"})
        d["det_conf"] = 1.0
    d = d.sort_values("det_conf", ascending=False).drop_duplicates(["frame", "team"])
    maxgap = int(round(max_gap_s * fps))
    out = []
    for team, g in d.groupby("team"):
        g = g.sort_values("frame")
        fr = g.frame.values
        al = g.alliance.iloc[0]
        base = pd.DataFrame(dict(frame=fr, t=fr / fps, team=int(team), alliance=al, fx=g.kf_fx.values,
                                 fy=g.kf_fy.values, vx=g.kf_vx.values, vy=g.kf_vy.values,
                                 observed=True, id_conf=g.id_conf.values))
        extra = []
        for a, b in zip(range(len(fr) - 1), range(1, len(fr))):
            gap = fr[b] - fr[a]
            if 1 < gap <= maxgap:
                ff = np.arange(fr[a] + 1, fr[b])
                w = (ff - fr[a]) / gap
                fx = base.fx.values[a] + w * (base.fx.values[b] - base.fx.values[a])
                fy = base.fy.values[a] + w * (base.fy.values[b] - base.fy.values[a])
                vx = np.full(len(ff), (base.fx.values[b] - base.fx.values[a]) * fps / gap)
                vy = np.full(len(ff), (base.fy.values[b] - base.fy.values[a]) * fps / gap)
                ic = np.minimum(base.id_conf.values[a], base.id_conf.values[b])
                extra.append(pd.DataFrame(dict(frame=ff, t=ff / fps, team=int(team), alliance=al, fx=fx,
                                               fy=fy, vx=vx, vy=vy, observed=False, id_conf=ic)))
        full = pd.concat([base] + extra, ignore_index=True).sort_values("frame")
        out.append(full)
    pos = pd.concat(out, ignore_index=True)
    pos["speed"] = np.hypot(pos.vx, pos.vy)
    pos["held"] = 0
    pos = pos[COLS].sort_values(["team", "frame"]).reset_index(drop=True)
    pos["observed"] = pos.observed.astype(bool)
    if events is not None and len(events):
        pos = apply_held(pos, events, max_held)
    return pos


def apply_held(pos, events, max_held=3):
    """Fill the `held` column from intake (+1) and shot (-1) events, capped to [0, max_held]."""
    pos = pos.copy()
    ev = events[events.type.isin(["intake", "shot"])].sort_values("frame")
    for team, g in ev.groupby("team"):
        m = (pos.team == team).values
        if not m.any():
            continue
        frames = pos.frame.values[m]
        held = np.zeros(len(frames), dtype=int)
        cur, last = 0, 0
        for r in g.itertuples():
            held[(frames >= last) & (frames < r.frame)] = cur
            cur = min(max_held, cur + 1) if r.type == "intake" else max(0, cur - 1)
            last = r.frame
        held[frames >= last] = cur
        pos.loc[m, "held"] = held
    return pos
