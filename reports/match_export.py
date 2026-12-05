"""Per-match raw scouting export + event-wide workbook.

Per match (data/matches/<run>/export/):
  robot_track.csv    every frame x robot: match time, period, field x/y (in), seen/motion/estimated, speed
  auto_paths.csv     robot_track during AUTO only;  auto_paths.png  paths drawn on the BioBuzz field
  shots.csv          each shot: team, match time, period, shooter field x/y, still time before release, made
  robot_summary.csv  per team: distance per period, shots/makes, median still time, NO_MOVEMENT flag
Event-wide (data/scouting/): all_<table>.csv (one row set per match, re-runs replace that match) and
scouting.xlsx with one sheet per table.

Periods use the clock model from ingest/split_vod: auto 0-30 s, transition 30-38 s, teleop 38-158 s
(match time = clip time - match_start_in_clip_s).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

AUTO_S, TRANS_S, MATCH_S = 30.0, 38.0, 158.0
NO_MOVE_IN = 12.0     # a robot whose field position never strays > this from its start is flagged


def period(mt):
    return np.select([mt < 0, mt < AUTO_S, mt < TRANS_S, mt <= MATCH_S], ["pre", "auto", "transition", "teleop"], "post")


MAX_SPEED_IN_S = 110.0   # no FTC drivetrain is faster: bigger moves are tracking/identity jumps
WALL_IN = 7.0            # robot centre can't be closer than ~half a robot to the wall


def plausible_path(fx, fy, fps, max_speed=MAX_SPEED_IN_S, accept_after_s=1.0):
    """Median-smooth, reject points needing an impossible speed (interpolate over them), clamp inside the walls.
    If the 'impossible' position persists > accept_after_s it is accepted (the robot really is there:
    the earlier stretch was the wrong robot). Returns (x, y, rejected_mask, n_jumps_accepted)."""
    x = pd.Series(fx).rolling(7, center=True, min_periods=1).median().to_numpy()
    y = pd.Series(fy).rolling(7, center=True, min_periods=1).median().to_numpy()
    n = len(x); bad = np.zeros(n, bool); jumps = 0
    if n == 0:
        return x, y, bad, 0
    lx, ly, lk, pend = x[0], y[0], 0, None
    for k in range(1, n):
        if np.hypot(x[k] - lx, y[k] - ly) <= max_speed * (k - lk) / fps + 4.0:
            lx, ly, lk, pend = x[k], y[k], k, None
        else:
            bad[k] = True
            if pend is None or np.hypot(x[k] - x[pend], y[k] - y[pend]) > max_speed * (k - pend) / fps + 4.0:
                pend = k
            elif (k - pend) / fps >= accept_after_s:   # consistently somewhere else: take it
                bad[pend:k + 1] = False; lx, ly, lk, pend = x[k], y[k], k, None; jumps += 1
    xs, ys = pd.Series(np.where(bad, np.nan, x)).interpolate(limit_direction="both"), pd.Series(np.where(bad, np.nan, y)).interpolate(limit_direction="both")
    return (np.clip(xs.to_numpy(), WALL_IN, 144 - WALL_IN), np.clip(ys.to_numpy(), WALL_IN, 144 - WALL_IN), bad, jumps)


def export(run, match_id, tr, shots, alliance, Hm, fps, start, match_start, field_img, sess=None):
    run = Path(run); out = run / "export"; out.mkdir(exist_ok=True)
    g = cv2.perspectiveTransform(tr[["x", "y"]].to_numpy(np.float32)[None], Hm)[0]
    t = tr.drop(columns=[c for c in ("box",) if c in tr]).copy()
    t["match"] = match_id
    t["fx_raw"], t["fy_raw"] = g[:, 0].round(1), g[:, 1].round(1)
    t["clip_t"] = (start + t.frame / fps).round(3)
    t["match_t"] = (t.clip_t - match_start).round(3)
    t["period"] = period(t.match_t.to_numpy())
    t["alliance"] = t.team.map(alliance)
    t["state"] = np.where(t.seen, "seen", np.where(t.get("flow", False), "motion", "estimated"))
    t = t.sort_values(["team", "frame"])
    # every team gets a row for every frame: gaps (no slot carried this team) are interpolated, ends held
    known = [tm for tm in alliance if (t.team == tm).any()]
    if known:
        fr_all = np.arange(int(t.frame.min()), int(t.frame.max()) + 1)
        parts = []
        for tm in known:
            d = t[t.team == tm].drop_duplicates("frame").set_index("frame").reindex(fr_all)
            gap = d.fx_raw.isna()
            for c in ("fx_raw", "fy_raw", "x", "y"):
                d[c] = d[c].interpolate(limit_direction="both")
            d["team"] = tm; d["seen"] = d.seen.fillna(False).astype(bool)
            d["state"] = np.where(gap, "estimated", d.state)
            d["match"], d["alliance"] = match_id, alliance.get(tm)
            d["clip_t"] = (start + d.index / fps).round(3); d["match_t"] = (d.clip_t - match_start).round(3)
            d["period"] = period(d.match_t.to_numpy())
            parts.append(d.reset_index().rename(columns={"index": "frame"}))
        t = pd.concat(parts + [t[~t.team.isin(known)]], ignore_index=True).sort_values(["team", "frame"])
    if "team_conf" not in t:
        t["team_conf"] = np.nan
    t["field_x_in"] = t["field_y_in"] = np.nan; t["rejected"] = False
    for team, idx in t.groupby("team").indices.items():
        ix = t.index[idx]
        px, py, bad, _ = plausible_path(t.loc[ix, "fx_raw"].to_numpy(), t.loc[ix, "fy_raw"].to_numpy(), fps)
        t.loc[ix, "field_x_in"], t.loc[ix, "field_y_in"], t.loc[ix, "rejected"] = px.round(1), py.round(1), bad
    t["state"] = np.where(t.rejected, "corrected", t.state)
    w = max(5, int(fps / 2))
    t["speed_in_s"] = (t.groupby("team")[["field_x_in", "field_y_in"]].diff(w).pow(2).sum(axis=1) ** .5 / (w / fps)).round(1)
    cols = ["match", "team", "alliance", "frame", "clip_t", "match_t", "period", "field_x_in", "field_y_in",
            "speed_in_s", "state", "x", "y", "fx_raw", "fy_raw", "team_conf"]
    t = t[cols].rename(columns={"x": "img_x", "y": "img_y"})
    t.to_csv(out / "robot_track.csv", index=False)
    auto = t[t.period == "auto"]; auto.to_csv(out / "auto_paths.csv", index=False)

    # shots with field positions
    if shots is not None and len(shots):
        s = shots.drop(columns=[c for c in ("path",) if c in shots]).copy()
        s["match"] = match_id
        s["clip_t"] = (start + s.f_start / fps).round(3); s["match_t"] = (s.clip_t - match_start).round(3)
        s["period"] = period(s.match_t.to_numpy()); s["alliance"] = s.team.map(alliance)
        pos = t.set_index(["team", "frame"])[["field_x_in", "field_y_in"]]
        s["shooter_x_in"] = [pos.loc[(tm, f)].field_x_in if (tm, f) in pos.index else np.nan for tm, f in zip(s.team, s.f_start)]
        s["shooter_y_in"] = [pos.loc[(tm, f)].field_y_in if (tm, f) in pos.index else np.nan for tm, f in zip(s.team, s.f_start)]
        s = s[["match", "team", "alliance", "clip_t", "match_t", "period", "shooter_x_in", "shooter_y_in", "still_s", "made"]
              + [c for c in ("outcome", "inferred", "confidence", "source") if c in s]]
    else:
        s = pd.DataFrame(columns=["match", "team", "alliance", "clip_t", "match_t", "period", "shooter_x_in", "shooter_y_in", "still_s", "made"])
    s.to_csv(out / "shots.csv", index=False)

    # per-team summary + broken-robot flag
    rows = []
    for team, d in t[t.period.isin(["auto", "transition", "teleop"])].groupby("team"):
        step = np.hypot(d.field_x_in.diff(), d.field_y_in.diff()).fillna(0)
        step[step > 20] = 0  # ignore re-acquire jumps
        spread = np.hypot(d.field_x_in - d.field_x_in.iloc[0], d.field_y_in - d.field_y_in.iloc[0]).max()
        ss = s[s.team == team]
        rows.append(dict(match=match_id, team=team, alliance=alliance.get(team),
                         seconds_covered=round(len(d) / fps, 1),
                         dist_auto_in=round(step[d.period == "auto"].sum()), dist_teleop_in=round(step[d.period == "teleop"].sum()),
                         max_from_start_in=round(spread, 1),
                         shots=len(ss), makes=int(ss.made.sum()), misses=int((~ss.made.astype(bool)).sum()),
                         auto_shots=int((ss.period == "auto").sum()), still_med_s=ss.still_s.median() if len(ss) else None,
                         NO_MOVEMENT=bool(spread < NO_MOVE_IN)))
    summ = pd.DataFrame(rows)
    if sess is not None and len(sess):
        se = sess.copy(); se["match"] = match_id
        se["match_t_still"] = (start + se.f_still / fps - match_start).round(2)
        se.to_csv(out / "shooting_sessions.csv", index=False)
        agg = se.groupby("team").agg(sessions=("shots", "size"), spinup_avg_s=("spinup_s", "mean"),
                                     burst_avg_s=("burst_s", "mean"), shoot_total_avg_s=("total_s", "mean"),
                                     balls_per_session=("shots", "mean")).round(2).reset_index()
        summ = summ.merge(agg, on="team", how="left")
    summ.to_csv(out / "robot_summary.csv", index=False)

    # auto paths picture
    S = 720; k = S / 144
    img = cv2.resize(cv2.imread(str(field_img)), (S, S))
    for team, d in auto.groupby("team"):
        col = (60, 60, 255) if alliance.get(team) == "red" else (255, 150, 40)
        pts = np.stack([d.field_x_in * k, (144 - d.field_y_in) * k], 1).astype(np.int32)
        if len(pts):
            cv2.polylines(img, [pts], False, col, 3); cv2.circle(img, tuple(pts[0]), 8, col, -1)
            cv2.putText(img, f"{team} start", tuple(pts[0] + 10), 0, .6, (255, 255, 255), 2)
    for _, r in s[s.period == "auto"].dropna(subset=["shooter_x_in"]).iterrows():
        cv2.drawMarker(img, (int(r.shooter_x_in * k), int((144 - r.shooter_y_in) * k)), (0, 220, 0) if r.made else (0, 0, 255), cv2.MARKER_STAR, 22, 2)
    cv2.putText(img, f"{match_id} AUTO paths (dot = start, star = shot)", (10, 25), 0, .7, (255, 255, 255), 2)
    cv2.imwrite(str(out / "auto_paths.png"), img)

    if not run.name.endswith("_full"):   # test windows (e.g. Q02_tip) must not overwrite the real match in the event tables
        print(f"{run.name}: test window, event tables/Excel not updated (only *_full runs feed them)")
        return summ
    _append_event(run.parents[1] / "scouting", match_id, dict(robot_track=t, shots=s, robot_summary=summ,
                                                         **({"shooting_sessions": se} if sess is not None and len(sess) else {})))
    return summ


def _append_event(root, match_id, tables):
    root.mkdir(parents=True, exist_ok=True)
    allt = {}
    for name, df in tables.items():
        p = root / f"all_{name}.csv"
        old = pd.read_csv(p) if p.exists() else pd.DataFrame()
        if len(old) and "match" in old:
            old = old[old.match != match_id]
        allt[name] = pd.concat([old, df], ignore_index=True)
        allt[name].to_csv(p, index=False)
    xp = root / "scouting.xlsx"
    try:   # append mode replaces only these data sheets, so Competition / Match log / user sheets survive
        kw = dict(mode="a", if_sheet_exists="replace") if xp.exists() else {}
        with pd.ExcelWriter(xp, engine="openpyxl", **kw) as xw:
            for name in [n for n in ("robot_summary", "shooting_sessions", "shots", "robot_track") if n in allt]:
                allt[name].to_excel(xw, sheet_name=name, index=False)
    except ImportError:
        print("openpyxl missing: wrote CSVs only (pip install openpyxl)")
        return
    try:   # competition-wide tabs (keeps hand-typed notes)
        from reports.competition_sheet import update_workbook, default_xlsx
        update_workbook(default_xlsx(root), root)
    except Exception as e:
        print(f"warning: competition sheet not updated: {e}")
    try:   # Autos tab (auto path pictures); last, because any later openpyxl re-save drops its images
        from reports.autos_sheet import update_autos, default_xlsx as _autos_xlsx
        update_autos(_autos_xlsx(root), root)
    except Exception as e:
        print(f"warning: autos sheet not updated: {e}")


def rebuild_event(matches_dir="data/matches", scouting_dir="data/scouting"):
    """Rebuild data/scouting/all_*.csv from every saved full-match export (data/matches/*_full/export/)."""
    root = Path(scouting_dir); root.mkdir(parents=True, exist_ok=True)
    names = {"robot_track": "robot_track.csv", "shots": "shots.csv", "robot_summary": "robot_summary.csv",
             "shooting_sessions": "shooting_sessions.csv"}
    for name, fn in names.items():
        parts = []
        for d in sorted(Path(matches_dir).glob("*_full")):
            p = d / "export" / fn
            if p.exists() and p.stat().st_size > 0:
                df = pd.read_csv(p)
                if name == "shooting_sessions" and "match" not in df:
                    df["match"] = d.name[:-5]
                parts.append(df)
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(root / f"all_{name}.csv", index=False)
    print("rebuilt from", [d.name for d in sorted(Path(matches_dir).glob("*_full"))])


if __name__ == "__main__":
    rebuild_event()
