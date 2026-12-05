"""Strategy / pick-list metrics from the tracked data.

Per team x match (data/scouting/all_strategy.csv):
  defense_s        teleop seconds within DEF_IN of an opponent robot while moving and not in a shooting session
  near_opp_s       teleop seconds within DEF_IN of any opponent (contact time, both roles)
  cycle_s          median time between the starts of consecutive shooting sessions (collect + drive + shoot)
  shoot_x/y_in     median shooting position, shoot_spread_in its spread (one spot vs. anywhere)
  auto_start_x/y   first auto position; auto_end_x/y last auto position
  (positions are alliance-relative: blue is mirrored to y' = 144 - y, so red and blue starts compare directly;
   red starts near y=15-40 on the camera side, blue near y=130 in the data; shooting spots are NOT mirrored:
   both alliances shoot from the camera side in the data)
  est_points       2 per make (pollen in cell) + share of the alliance's TIP points by share of alliance makes
                   + 3 if it left in auto (moved > 12 in)
Per team (all_team_profile.csv): averages, consistency (sd of est_points), role, OPR / npOPR (no fouls) solved
from the official results screens, and a pick score for OUR_TEAM
(configs/biobuzz.yaml our_team) explained in the Picks tab.

python -m reports.strategy
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEF_IN = 30.0
FPS = 30.0


def _our_team():
    try:
        return int(yaml.safe_load(open("configs/biobuzz.yaml")).get("our_team"))
    except Exception:
        return None


def team_match_rows(tr, shots, sess, rp):
    out = []
    tr = tr[pd.to_numeric(tr.team, errors="coerce").notna()].copy()
    tr["team"] = tr.team.astype(int)
    for mid, m in tr.groupby("match"):
        tele = m[m.period == "teleop"]
        grid = {t: g.set_index("frame")[["field_x_in", "field_y_in", "speed_in_s", "alliance"]] for t, g in tele.groupby("team")}
        ms = shots[shots.match == mid] if len(shots) else shots
        mss = sess[sess.match == mid] if len(sess) and "match" in sess else pd.DataFrame()
        for t, g in grid.items():
            al = g.alliance.iloc[0]
            opp = [o for o, og in grid.items() if og.alliance.iloc[0] != al]
            near = pd.Series(False, index=g.index)
            for o in opp:
                og = grid[o].reindex(g.index)
                near |= np.hypot(g.field_x_in - og.field_x_in, g.field_y_in - og.field_y_in) < DEF_IN
            shooting = pd.Series(False, index=g.index)
            ts = mss[mss.team.astype(str) == str(t)] if len(mss) else mss
            for _, s in ts.iterrows():
                if "f_still" in s and "f_move" in s:
                    shooting |= (g.index >= s.f_still) & (g.index <= s.f_move)
            moving = g.speed_in_s.fillna(0) > 10
            tsh = ms[ms.team.astype(str) == str(t)] if len(ms) else ms
            made = tsh[tsh.made.astype(str).str.lower() == "true"] if len(tsh) else tsh
            al_made = ms[(ms.alliance == al) & (ms.made.astype(str).str.lower() == "true")] if len(ms) else ms
            tips = rp[(rp.match == mid) & (rp.alliance == al)].tips if len(rp) and "tips" in rp else pd.Series(dtype=float)
            tips = float(tips.iloc[0]) if len(tips) and tips.iloc[0] == tips.iloc[0] else 0.0
            share = len(made) / len(al_made) if len(al_made) else 0.5
            auto = m[(m.team == t) & (m.period == "auto")]
            left = len(auto) and np.hypot(auto.field_x_in - auto.field_x_in.iloc[0], auto.field_y_in - auto.field_y_in.iloc[0]).max() > 12
            fy = (lambda v: 144 - v) if al == "blue" else (lambda v: v)
            starts = sorted(ts.f_still) if len(ts) and "f_still" in ts else []
            out.append(dict(
                match=mid, team=t, alliance=al,
                defense_s=round(float((near & moving & ~shooting).sum()) / FPS, 1),
                near_opp_s=round(float(near.sum()) / FPS, 1),
                cycle_s=round(float(np.median(np.diff(starts))) / FPS, 1) if len(starts) >= 2 else None,
                shoot_x_in=round(float(tsh.shooter_x_in.median()), 1) if len(tsh) and tsh.shooter_x_in.notna().any() else None,
                shoot_y_in=round(float(tsh.shooter_y_in.median()), 1) if len(tsh) and tsh.shooter_y_in.notna().any() else None,
                shoot_spread_in=round(float(np.hypot(tsh.shooter_x_in.std(), tsh.shooter_y_in.std())), 1) if len(tsh) > 2 else None,
                auto_start_x_in=round(float(auto.field_x_in.iloc[0]), 1) if len(auto) else None,
                auto_start_y_in=round(float(fy(auto.field_y_in.iloc[0])), 1) if len(auto) else None,
                auto_end_x_in=round(float(auto.field_x_in.iloc[-1]), 1) if len(auto) else None,
                auto_end_y_in=round(float(fy(auto.field_y_in.iloc[-1])), 1) if len(auto) else None,
                makes=len(made), shots=len(tsh),
                est_points=round(2 * len(made) + 20 * tips * share + (3 if left else 0), 1)))
    return pd.DataFrame(out)


def opr(off, ridge=1.0):
    """Offensive power rating from official alliance scores (least squares: alliance score = sum of its two
    teams' contributions; ridge keeps it stable with few matches). npOPR uses score minus FOUL points."""
    if off is None or not len(off):
        return pd.Series(dtype=float), pd.Series(dtype=float)
    o = off.dropna(subset=["team1", "team2", "score"])
    teams = sorted(set(o.team1.astype(int)) | set(o.team2.astype(int)))
    ix = {t: i for i, t in enumerate(teams)}
    A = np.zeros((len(o), len(teams)))
    for k, (a, b) in enumerate(zip(o.team1.astype(int), o.team2.astype(int))):
        A[k, ix[a]] = A[k, ix[b]] = 1
    res = []
    for y in (o.score.to_numpy(float), (o.score - o.foul.fillna(0)).to_numpy(float)):
        mu = y.mean() / 2
        x = np.linalg.solve(A.T @ A + ridge * np.eye(len(teams)), A.T @ (y - 2 * mu)) + mu
        res.append(pd.Series(x, index=teams).round(1))
    return res[0], res[1]


def profiles(tm, qual=None, off=None):
    if not len(tm):
        return pd.DataFrame()
    ours = _our_team()
    g = tm.groupby("team")
    p = pd.DataFrame(dict(
        matches=g.match.nunique(), est_points=g.est_points.mean().round(1), est_points_sd=g.est_points.std().round(1),
        makes=g.makes.mean().round(1), defense_s=g.defense_s.mean().round(1), cycle_s=g.cycle_s.median().round(1),
        shoot_x_in=g.shoot_x_in.median().round(0), shoot_y_in=g.shoot_y_in.median().round(0),
        auto_start_x_in=g.auto_start_x_in.median().round(0), auto_start_y_in=g.auto_start_y_in.median().round(0)))
    o_all, o_np = opr(off)
    if len(o_np):
        p["npopr"] = o_np.reindex(p.index)
        p["opr"] = o_all.reindex(p.index)
    p["role"] = np.where(p.defense_s > 25, np.where(p.makes >= 6, "scorer + defends", "defender"),
                         np.where(p.makes >= 6, "scorer", "support"))
    if qual is not None and len(qual):
        p["data_ok"] = qual.assign(team=qual.team.astype(int)).groupby("team").grade.apply(lambda s: s.isin(["A", "B"]).mean()).round(2)
    if ours in p.index:
        o = p.loc[ours]
        d_auto = np.hypot(p.auto_start_x_in - o.auto_start_x_in, p.auto_start_y_in - o.auto_start_y_in)
        d_shoot = np.hypot(p.shoot_x_in - o.shoot_x_in, p.shoot_y_in - o.shoot_y_in)
        p["auto_clash"] = (d_auto < 24).map({True: "same start as us", False: "ok"})
        p["shoot_overlap"] = (d_shoot < 30).map({True: "same shooting spot", False: "different spot"})
        cons = 1 - (p.est_points_sd.fillna(p.est_points_sd.median()) / p.est_points.clip(lower=1)).clip(0, 1)
        base_pts = p.npopr.fillna(p.est_points) if "npopr" in p else p.est_points
        p["pick_score"] = (base_pts + 10 * cons - 8 * (d_auto < 24) - 5 * (d_shoot < 30)
                           + np.where(p.role.str.contains("defend"), 5, 0)).round(1)
        p.loc[ours, "pick_score"] = np.nan
    else:
        p["pick_score"] = p.est_points
    return p.sort_values("pick_score", ascending=False)


def build(scouting_dir="data/scouting"):
    sd = Path(scouting_dir)
    rd = lambda n: pd.read_csv(sd / n) if (sd / n).exists() else pd.DataFrame()
    tr, shots, sess, rp, qual = rd("all_robot_track.csv"), rd("all_shots.csv"), rd("all_shooting_sessions.csv"), rd("all_rp.csv"), rd("all_quality.csv")
    if len(sess) and "match" not in sess:
        sess = pd.DataFrame()
    tm = team_match_rows(tr, shots, sess, rp) if len(tr) else pd.DataFrame()
    tm.to_csv(sd / "all_strategy.csv", index=False)
    off = rd("official_results.csv")
    pr = profiles(tm, qual, off)
    pr.to_csv(sd / "all_team_profile.csv")
    return tm, pr


if __name__ == "__main__":
    tm, pr = build()
    pd.set_option("display.width", 220)
    print(pr.to_string())
