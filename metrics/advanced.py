"""Advanced per-team-per-match stats (periods, defense, park, zones, heading, idle, accel, possession).

Reads robot_positions / events / overlay / frames parquet from out_dir, writes
advanced_metrics.parquet and advanced_metrics.csv (one row per team).
Match periods come from the overlay clock (seconds remaining); config `match` in the game yaml:
auto_s, transition_s, teleop_s, endgame_s (default 30, the last endgame_s of teleop is "endgame").
Optional `advanced` section in game_cfg overrides thresholds (see DEFAULTS).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULTS = dict(near_in=24.0, contact_in=20.0, contact_dspeed=10.0, contact_lag_s=0.2, contact_gap_s=1.0,
                idle_speed=3.0, heading_min_speed=6.0, defended_frac=0.25)
DEFAULT_ZONES = Path(__file__).resolve().parents[1] / "configs" / "biobuzz_zones.yaml"


def _read(out_dir, name):
    p = Path(out_dir) / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def period_names(match):
    names = ["auto"]
    if match.get("transition_s", 0) > 0:
        names.append("transition")
    return names + ["teleop", "endgame"]


def assign_period(elapsed, match):
    """elapsed: array of seconds since match start -> array of period names ('' outside the match)."""
    a = float(match.get("auto_s", 30)); tr = float(match.get("transition_s", 0))
    te = float(match.get("teleop_s", 120)); eg = float(match.get("endgame_s", 30))
    total = a + tr + te
    e = np.asarray(elapsed, float)
    out = np.full(e.shape, "", dtype=object)
    out[(e >= 0) & (e < a)] = "auto"
    if tr > 0:
        out[(e >= a) & (e < a + tr)] = "transition"
    out[(e >= a + tr) & (e < total - eg)] = "teleop"
    out[(e >= total - eg) & (e <= total)] = "endgame"
    return out


def elapsed_from_clock(t, overlay, match, t_ref):
    """Match elapsed seconds at times t, from overlay clock_s (remaining). Falls back to t - t_ref."""
    t = np.asarray(t, float)
    total = float(match.get("auto_s", 30)) + float(match.get("transition_s", 0)) + float(match.get("teleop_s", 120))
    if overlay is not None and len(overlay) and "clock_s" in overlay:
        ov = overlay.dropna(subset=["clock_s"]).sort_values("t")
        if len(ov):
            tv = ov.t.values.astype(float); ev = total - ov.clock_s.values.astype(float)
            el = np.interp(t, tv, ev)
            el = np.where(t < tv[0], ev[0] - (tv[0] - t), el)
            return np.where(t > tv[-1], ev[-1] + (t - tv[-1]), el)
    return t - t_ref


def load_zones(game_cfg, zones_path=None):
    if game_cfg.get("zones"):
        return game_cfg["zones"]
    from common.config import load_yaml
    p = Path(zones_path or game_cfg.get("zones_path") or DEFAULT_ZONES)
    return load_yaml(p) if p.exists() else {"zones": {}, "park": {}}


def _inside(poly, x, y):
    from matplotlib.path import Path as MPath
    pts = np.column_stack([x, y])
    ok = np.isfinite(pts).all(1)
    res = np.zeros(len(pts), bool)
    if ok.any():
        res[ok] = MPath(np.asarray(poly, float)).contains_points(pts[ok])
    return res


def _runs(mask):
    """(start_idx, end_idx_inclusive) of True runs."""
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def _edges(cond, gap):
    """Count contact events: runs of True frames merged when closer than gap frames."""
    idx = np.where(cond)[0]
    if not len(idx):
        return 0
    return 1 + int((np.diff(idx) > gap).sum())


def compute_advanced(out_dir, game_cfg, zones_cfg=None, write=True):
    cfg = {**DEFAULTS, **(game_cfg.get("advanced") or {})}
    match = game_cfg.get("match", {})
    periods = period_names(match)
    pos = _read(out_dir, "robot_positions")
    ev = _read(out_dir, "events")
    ov = _read(out_dir, "overlay")
    frames = _read(out_dir, "frames")
    zc = zones_cfg if zones_cfg is not None else load_zones(game_cfg)
    zones = zc.get("zones", {}) or {}
    park = zc.get("park", {}) or {}
    cols = _columns(periods, zones)
    if pos.empty:
        df = pd.DataFrame(columns=cols)
        _write(df, out_dir, write)
        return df
    pos = pos.sort_values(["team", "frame"]).reset_index(drop=True)
    f0, f1 = int(pos.frame.min()), int(pos.frame.max())
    tsrc = frames if len(frames) and "t" in frames else pos
    tmin = float(tsrc.t.min())
    span = float(tsrc.frame.max() - tsrc.frame.min())
    dt = float(tsrc.t.max() - tsrc.t.min()) / span if span > 0 else 1.0 / 30
    fps = 1.0 / dt
    fr = np.arange(f0, f1 + 1)
    t_full = tmin + (fr - tsrc.frame.min()) * dt
    el_full = elapsed_from_clock(t_full, ov, match, tmin)
    per_full = assign_period(el_full, match)
    eg_start = float(match.get("auto_s", 30)) + float(match.get("transition_s", 0)) + float(match.get("teleop_s", 120)) \
        - float(match.get("endgame_s", 30))

    # pivot matrices frame x team
    teams = sorted(int(t) for t in pos.team.unique())
    alli = pos.groupby("team").alliance.first().to_dict()

    def piv(col):
        return pos.pivot_table(index="frame", columns="team", values=col, aggfunc="last").reindex(fr)[teams]

    X, Y, S = piv("fx"), piv("fy"), piv("speed")
    VX, VY = piv("vx"), piv("vy")
    H = piv("held") if "held" in pos else None
    lag = max(1, int(round(cfg["contact_lag_s"] * fps)))
    dS = S - S.shift(lag)

    own_x = {a: game_cfg.get("goals", {}).get(a, {}).get("x") for a in ("red", "blue")}
    mid = float(game_cfg.get("field", {}).get("width_in", 144)) / 2

    def opp_half(a, x):
        o = "blue" if a == "red" else "red"
        if own_x.get(a) is None or own_x.get(o) is None:
            return np.zeros(len(x), bool)
        return np.abs(x - own_x[o]) < np.abs(x - own_x[a])

    # events with period
    if len(ev):
        ev = ev.copy()
        ev["period"] = assign_period(elapsed_from_clock(ev.t.values, ov, match, tmin), match)

    # defense matrices: per (team, opp) distance
    dist = {}
    for T in teams:
        for O in teams:
            if alli[T] != alli[O]:
                dist[(T, O)] = np.hypot(X[T].values - X[O].values, Y[T].values - Y[O].values)

    # opponent shot cycle intervals (opp -> list of (t0, t1))
    cyc = {}
    if len(ev):
        for O in teams:
            st = np.sort(ev[(ev.team == O) & (ev.type == "shot")].t.values)
            cyc[O] = list(zip(st[:-1], st[1:])) if len(st) > 1 else []

    rows = []
    for T in teams:
        r = {c: np.nan for c in cols}
        r.update(team=T, alliance=alli[T])
        x, y, s = X[T].values, Y[T].values, S[T].values
        have = np.isfinite(x)
        opps = [O for O in teams if alli[O] != alli[T]]
        if opps:
            D = np.column_stack([np.where(np.isfinite(dist[(T, O)]), dist[(T, O)], np.inf) for O in opps])
            near = (D.min(1) < cfg["near_in"]) & have
        else:
            D, near = np.empty((len(fr), 0)), np.zeros(len(fr), bool)
        ohalf = opp_half(alli[T], x) & have
        idle = have & (s < cfg["idle_speed"])
        held = (H[T].values > 0) & have if H is not None else np.zeros(len(fr), bool)
        step = np.hypot(np.diff(x, prepend=np.nan), np.diff(y, prepend=np.nan))
        step = np.where(np.isfinite(step) & (np.diff(fr, prepend=fr[0] - 1) == 1), step, 0.0)

        # contacts (per-period via the frame where contact starts)
        contact_idx = []
        for j, O in enumerate(opps):
            d = dist[(T, O)]
            sc = np.nan_to_num(np.abs(dS[T].values), nan=0) >= cfg["contact_dspeed"]
            so = np.nan_to_num(np.abs(dS[O].values), nan=0) >= cfg["contact_dspeed"]
            c = np.isfinite(d) & (d < cfg["contact_in"]) & (sc | so)
            idx = np.where(c)[0]
            if len(idx):
                starts = idx[np.concatenate([[True], np.diff(idx) > cfg["contact_gap_s"] * fps])]
                contact_idx.extend(starts.tolist())
        contact_idx = np.array(sorted(contact_idx), int)

        # accel
        acc = np.diff(s) / dt
        acc = np.where(np.isfinite(acc), acc, np.nan)
        valid_acc = acc[np.isfinite(acc)]

        # period-split time metrics
        pm = {p: (per_full == p) & have for p in periods}
        allm = np.zeros(len(fr), bool)
        for p in periods:
            allm |= pm[p]
        masks = {"": have, **{f"_{p}": pm[p] for p in periods}}
        for suf, m in masks.items():
            r[f"time_s{suf}"] = m.sum() * dt
            r[f"distance_in{suf}"] = float(step[m].sum())
            r[f"mean_speed_in_s{suf}"] = float(np.nanmean(s[m])) if m.any() else np.nan
            r[f"idle_s{suf}"] = (idle & m).sum() * dt
            r[f"idle_frac{suf}"] = (idle & m).sum() / m.sum() if m.any() else np.nan
            r[f"possession_s{suf}"] = (held & m).sum() * dt
            r[f"near_opp_s{suf}"] = (near & m).sum() * dt
            r[f"opp_half_s{suf}"] = (ohalf & m).sum() * dt
            cm = np.zeros(len(fr), bool)
            cm[contact_idx] = True
            r[f"contacts{suf}"] = int((cm & m).sum())
            if len(ev):
                e = ev[(ev.team == T) & ((ev.period != "") if suf == "" else (ev.period == suf[1:]))]
                for typ, nm in (("intake", "intakes"), ("shot", "shots"), ("make", "makes"),
                                ("miss", "misses"), ("volley", "volleys")):
                    r[f"{nm}{suf}"] = int((e.type == typ).sum())
            else:
                for nm in ("intakes", "shots", "makes", "misses", "volleys"):
                    r[f"{nm}{suf}"] = 0
        r["possession_frac"] = r["possession_s"] / r["time_s"] if r["time_s"] else np.nan
        r["near_opp_frac"] = r["near_opp_s"] / r["time_s"] if r["time_s"] else np.nan
        r["opp_half_frac"] = r["opp_half_s"] / r["time_s"] if r["time_s"] else np.nan

        # accel stats
        if len(valid_acc):
            r.update(accel_mean_abs=float(np.abs(valid_acc).mean()), accel_max=float(valid_acc.max()),
                     decel_max=float(valid_acc.min()), accel_p95=float(np.percentile(np.abs(valid_acc), 95)))

        # heading from velocity
        vx, vy = VX[T].values, VY[T].values
        hv = have & (np.hypot(vx, vy) >= cfg["heading_min_speed"])
        r["heading_valid_frac"] = hv.sum() / have.sum() if have.any() else np.nan
        if hv.any():
            ang = np.arctan2(vy[hv], vx[hv])
            c, sn = np.cos(ang).mean(), np.sin(ang).mean()
            r["heading_mean_deg"] = float(np.degrees(np.arctan2(sn, c)) % 360)
            r["heading_resultant"] = float(np.hypot(c, sn))

        # zone occupancy
        inz = {}
        for zn, poly in zones.items():
            inz[zn] = _inside(poly, x, y)
            r[f"zone_{zn}_frac"] = inz[zn].sum() / have.sum() if have.any() else np.nan

        # endgame / park
        pz = [z for z in park.get(alli[T], []) if z in inz]
        valid = np.where(have & (per_full != ""))[0]
        last = valid[-1] if len(valid) else (np.where(have)[0][-1] if have.any() else None)
        if last is not None:
            r["final_fx"], r["final_fy"] = float(x[last]), float(y[last])
            hit = [z for z in pz if inz[z][last]] + [z for z in inz if inz[z][last]]
            r["final_zone"] = hit[0] if hit else ""
            in_park = np.zeros(len(fr), bool)
            for z in pz:
                in_park |= inz[z]
            r["parked"] = bool(in_park[last])
            r["park_time_s"] = np.nan
            if in_park[last]:
                run = [rr for rr in _runs(in_park) if rr[1] >= last][0]
                r["park_time_s"] = float(max(0.0, el_full[run[0]] - eg_start))
        r["park_zone_s"] = float(sum(inz[z][have].sum() for z in pz)) * dt if pz else 0.0

        # opponent cycle slowdown while defended by T
        dcyc, ucyc = [], []
        if len(ev):
            for j, O in enumerate(opps):
                for a, b in cyc.get(O, []):
                    m = (t_full >= a) & (t_full <= b)
                    if not m.any():
                        continue
                    nr = np.mean(D[m, j] < cfg["near_in"]) if D.shape[1] else 0.0
                    (dcyc if nr >= cfg["defended_frac"] else ucyc).append(b - a)
        r["opp_cycles_defended"] = len(dcyc)
        r["opp_cycle_defended_mean_s"] = float(np.mean(dcyc)) if dcyc else np.nan
        r["opp_cycle_undefended_mean_s"] = float(np.mean(ucyc)) if ucyc else np.nan
        r["opp_cycle_slowdown_s"] = (r["opp_cycle_defended_mean_s"] - r["opp_cycle_undefended_mean_s"]
                                     if dcyc and ucyc else np.nan)
        rows.append(r)
    df = pd.DataFrame(rows)
    df = df[[c for c in cols if c in df.columns] + [c for c in df.columns if c not in cols]]
    _write(df, out_dir, write)
    return df


def _columns(periods, zones):
    base = ["team", "alliance"]
    for suf in [""] + [f"_{p}" for p in periods]:
        base += [f"{n}{suf}" for n in ("time_s", "distance_in", "mean_speed_in_s", "idle_s", "idle_frac",
                                       "possession_s", "near_opp_s", "opp_half_s", "contacts",
                                       "intakes", "shots", "makes", "misses", "volleys")]
    base += ["possession_frac", "near_opp_frac", "opp_half_frac", "accel_mean_abs", "accel_max", "decel_max",
             "accel_p95", "heading_valid_frac", "heading_mean_deg", "heading_resultant"]
    base += [f"zone_{z}_frac" for z in zones]
    base += ["final_fx", "final_fy", "final_zone", "parked", "park_time_s", "park_zone_s",
             "opp_cycles_defended", "opp_cycle_defended_mean_s", "opp_cycle_undefended_mean_s",
             "opp_cycle_slowdown_s"]
    return base


def _write(df, out_dir, write):
    if write:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / "advanced_metrics.parquet", index=False)
        df.to_csv(out / "advanced_metrics.csv", index=False)
