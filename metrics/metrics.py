"""Per-team scouting metrics from positions + events."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLS = ["team", "alliance", "frames_observed", "coverage_frac", "intakes", "shots", "makes", "misses",
        "accuracy", "est_points", "cycle_time_med_s", "cycle_time_mean_s", "shot_duration_med_s",
        "intake_to_shot_med_s", "volleys", "distance_in", "max_speed_in_s", "mean_speed_in_s",
        "id_conf_mean"]


def _med(x):
    return float(np.median(x)) if len(x) else np.nan


def compute_metrics(positions, events, game_cfg, fps, frames=None, teams=None):
    """teams: optional dict team->alliance so teams with no data still get a row."""
    unit = (game_cfg.get("points", {}).get("cell") or {}).get("teleop", 2)
    pos = positions if positions is not None and len(positions) else pd.DataFrame(columns=["team", "alliance"])
    ev = events if events is not None and len(events) else pd.DataFrame(columns=["team", "alliance", "type"])
    alliances = {}
    for df in (pos, ev):
        for t, a in zip(df.team, df.alliance):
            alliances.setdefault(int(t), a)
    for t, a in (teams or {}).items():
        alliances.setdefault(int(t), a)
    if frames is not None and len(frames):
        total = len(frames)
        wide = set(frames.frame[frames.is_wide.astype(bool)]) if "is_wide" in frames else set(frames.frame)
    elif len(pos):
        total = int(pos.frame.max() - pos.frame.min() + 1)
        wide = None
    else:
        total, wide = 0, None
    rows = []
    for team in sorted(alliances):
        p = pos[pos.team == team].sort_values("frame") if len(pos) else pos
        e = ev[ev.team == team].sort_values("frame") if len(ev) else ev
        obs = p[p.observed] if len(p) else p
        n_obs = int(len(obs))
        if wide is not None and len(obs):
            n_cov = int(obs.frame.isin(wide).sum())
        else:
            n_cov = n_obs
        shots = e[e.type == "shot"] if len(e) else e
        intakes = e[e.type == "intake"] if len(e) else e
        makes = e[e.type == "make"] if len(e) else e
        misses = e[e.type == "miss"] if len(e) else e
        n_sh, n_mk, n_ms = len(shots), len(makes), len(misses)
        sf = shots.t.values if len(shots) else np.array([])
        cyc = np.diff(sf) if len(sf) > 1 else np.array([])
        i2s = []
        it = intakes.t.values if len(intakes) else np.array([])
        prev = -np.inf
        for ts in sf:
            c = it[(it <= ts) & (it > prev)]
            if len(c):
                i2s.append(ts - c.max())
            prev = ts
        pts = float(sum(v if np.isfinite(v) else unit for v in makes.value)) if len(makes) else 0.0
        dist = 0.0
        if len(p) > 1:
            dist = float(np.hypot(np.diff(p.fx.values), np.diff(p.fy.values)).sum())
        sp = obs.speed.values if n_obs else np.array([])
        rows.append(dict(
            team=team, alliance=alliances[team], frames_observed=n_obs,
            coverage_frac=(n_cov / total) if total else 0.0,
            intakes=len(intakes), shots=n_sh, makes=n_mk, misses=n_ms,
            accuracy=(n_mk / (n_mk + n_ms)) if (n_mk + n_ms) else np.nan, est_points=pts,
            cycle_time_med_s=_med(cyc), cycle_time_mean_s=float(cyc.mean()) if len(cyc) else np.nan,
            shot_duration_med_s=_med(shots.value.values) if len(shots) else np.nan,
            intake_to_shot_med_s=_med(i2s),
            volleys=int((e.type == "volley").sum()) if len(e) else 0,
            distance_in=dist, max_speed_in_s=float(sp.max()) if len(sp) else np.nan,
            mean_speed_in_s=float(sp.mean()) if len(sp) else np.nan,
            id_conf_mean=float(p.id_conf.mean()) if len(p) else np.nan))
    return pd.DataFrame(rows, columns=COLS)
