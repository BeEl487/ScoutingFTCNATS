"""Per-match ranking points (from the broadcast score bar) and plausibility checks on our tracked data.

Raw inputs: data/matches/<id>_full/{score_series.csv, export/robot_track.csv, export/shots.csv, match_meta.json}.
Outputs (raw data, Excel only shows them):
  data/scouting/all_rp.csv          one row per match x alliance: bar score, TIPs, auto leave/park points, RP
  data/scouting/all_quality.csv     one row per match x team: plausibility checks + a quality grade A/B/C
Rules (BIOBUZZ manual 10.5.5): TIP 20, LEAVE 3, PARK 5; RP win 3 / tie 1, SWARM leave+park >= 16,
POLLINATOR 1 >= 4 TIPs, POLLINATOR 2 >= 7 TIPs. The live bar shows TIP/LEAVE/PARK only; pollen-in-cell
points (2 each) are added at rest, so the bar score is not the official final and win/tie is marked as
"bar" until official results are entered.

python -m reports.match_quality
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FPS = 30.0
MAX_SPEED_IN_S = 110.0     # faster than any FTC drivetrain: a jump in the track, not real movement
FIELD = (-6.0, 150.0)
try:
    BPT = float(yaml.safe_load(open("configs/biobuzz.yaml")).get("balls_per_tip", 3.5))
except Exception:
    BPT = 3.5      # field inches incl. a little calibration slack


def _rules():
    try:
        return yaml.safe_load(open("configs/biobuzz.yaml")).get("rp") or {}
    except Exception:
        return {}


def match_rp(run, mid):
    p = run / "score_series.csv"
    if not p.exists():
        return []
    sc = pd.read_csv(p)
    meta = json.load(open(run / "match_meta.json"))
    auto_end = int((38.0 + 0.5 + 1.5) * FPS)   # leave/park points appear by the end of the transition    # window starts 0.5 s before the match; allow 1.5 s for the bar
    r = _rules()
    rows = []
    for al in ("red", "blue"):
        if al not in sc or sc[al].notna().sum() == 0:
            rows.append(dict(match=mid, alliance=al, bar_readable=False))
            continue
        s = sc[["frame", al]].dropna()
        v = s[al].to_numpy(); f = s.frame.to_numpy()
        d = np.diff(v, prepend=v[0])
        tips_steps = int(sum(x // 20 for x in d if x >= 20))
        hv = sc.get(al + "_hive")
        tips_digit = int(hv.dropna().iloc[-1]) if hv is not None and hv.notna().sum() > len(sc) / 3 else None
        tips = tips_digit if tips_digit is not None else tips_steps
        small = [(fi, x % 20 if x >= 20 else x) for fi, x in zip(f, d) if x > 0 and x % 20]
        auto_lp = int(sum(x for fi, x in small if fi <= auto_end))
        end_lp = int(sum(x for fi, x in small if fi > auto_end))
        rows.append(dict(match=mid, alliance=al, bar_readable=True, teams=" ".join(map(str, meta["teams"].get(al, []))),
                         bar_score=int(v[-1]), tips=tips, tips_from="digit" if tips_digit is not None else "+20 steps",
                         auto_leave_park_pts=auto_lp, later_small_pts=end_lp,
                         rp_pollinator1=int(tips >= r.get("pollinator1_tips", 4)),
                         rp_pollinator2=int(tips >= r.get("pollinator2_tips", 7)),
                         swarm_pts_seen=auto_lp + end_lp,
                         rp_swarm_est=int(auto_lp + end_lp >= r.get("swarm_leave_park_pts", 16))))
    if len(rows) == 2 and all(x.get("bar_readable") for x in rows):
        a, b = rows
        for x, y in ((a, b), (b, a)):
            x["rp_win_bar"] = r.get("win", 3) if x["bar_score"] > y["bar_score"] else (r.get("tie", 1) if x["bar_score"] == y["bar_score"] else 0)
            x["rp_total_est"] = x["rp_win_bar"] + x["rp_pollinator1"] + x["rp_pollinator2"] + x["rp_swarm_est"]
    return rows


def match_quality(run, mid, rp_rows, official=None):
    tp = run / "export" / "robot_track.csv"
    if not tp.exists():
        return []
    tr = pd.read_csv(tp)
    sh = pd.read_csv(run / "export" / "shots.csv") if (run / "export" / "shots.csv").exists() else pd.DataFrame()
    meta = json.load(open(run / "match_meta.json"))
    tips = {r["alliance"]: r.get("tips") for r in rp_rows}
    alp = {r["alliance"]: r.get("auto_leave_park_pts") for r in rp_rows}
    out = []
    for al, ts in meta["teams"].items():
        al_makes = 0
        if len(sh):
            al_makes = int(sh[(sh.alliance == al) & sh.made.astype(bool)].shape[0])
        for t in ts:
            g = tr[tr.team.astype(str) == str(t)].sort_values("clip_t")
            if not len(g):
                out.append(dict(match=mid, team=t, alliance=al, grade="C", issues="not tracked"))
                continue
            rx = g.fx_raw.to_numpy() if "fx_raw" in g else g.field_x_in.to_numpy()
            ry = g.fy_raw.to_numpy() if "fy_raw" in g else g.field_y_in.to_numpy()
            off = float(np.mean((rx < FIELD[0]) | (rx > FIELD[1]) | (ry < FIELD[0]) | (ry > FIELD[1])))
            h = g.iloc[::15]   # 0.5 s steps on the published (smoothed) path
            sp = np.hypot(np.diff(h.field_x_in), np.diff(h.field_y_in)) / np.maximum(np.diff(h.clip_t), 1e-3)
            tele = int(np.sum(sp > MAX_SPEED_IN_S))
            corrected = float((g.state == "corrected").mean()) if "state" in g else 0.0
            seen = float((g.state == "seen").mean()) if "state" in g else np.nan
            if "team_conf" in g and g.team_conf.notna().any():
                g = g.assign(team_conf=g.team_conf)
            conf = float(g.team_conf.median()) if "team_conf" in g else np.nan
            auto = g[g.period == "auto"]
            auto_moved = float(np.hypot(auto.field_x_in - auto.field_x_in.iloc[0], auto.field_y_in - auto.field_y_in.iloc[0]).max()) if len(auto) else 0.0
            tshots = sh[sh.team.astype(str) == str(t)] if len(sh) else sh
            issues, notes = [], []   # notes: shown, but don't lower the grade
            if off > 0.20: issues.append(f"raw track off-field {off:.0%}")
            if corrected > 0.15: issues.append(f"{corrected:.0%} of path corrected")
            if tele > 3: issues.append(f"{tele} jumps")
            if seen == seen and seen < 0.3: issues.append(f"seen only {seen:.0%}")
            if conf == conf and conf < 2.0: issues.append("identity weak (few plate reads)")
            al_tips = tips.get(al)
            cal_makes, expected = None, None
            if official is not None and len(official):
                o = official[official.alliance == al]
                if len(o) and al_tips is not None and o.hive.iloc[0] == o.hive.iloc[0]:
                    left = (o.hive.iloc[0] - 20 * al_tips) / 2
                    if left < 0 or left != int(left):
                        issues.append(f"TIPs {al_tips} don't fit official HIVE {int(o.hive.iloc[0])}")
                    else:
                        # balls that went into the hive, from official data: BPT per TIP + balls left in cells
                        expected = BPT * al_tips + left
                        n_team = int((tshots.made.astype(str).str.lower() == "true").sum()) if len(tshots) else 0
                        share = n_team / al_makes if al_makes else 0.5
                        cal_makes = round(expected * share, 1)
                        if expected >= 4 and al_makes < 0.5 * expected:
                            issues.append(f"alliance makes {al_makes} vs ~{expected:.0f} from official HIVE (undercount)")
                        elif expected >= 2 and al_makes > 2 * expected + 4:
                            issues.append(f"alliance makes {al_makes} vs ~{expected:.0f} from official HIVE (overcount)")
            if al_tips is not None and al_makes < al_tips:
                issues.append(f"alliance makes {al_makes} < TIPs {al_tips}")
            if len(sh) and "team" in sh and t == ts[0]:
                unk = int(sh[(sh.alliance.isna()) | (~sh.team.astype(str).str.isdigit())].shape[0])
                if unk:
                    notes.append(f"{unk} shots in match not credited to a team")
            if len(tshots) and len(tshots) > 60:
                issues.append(f"{len(tshots)} shots (too many?)")
            lp = alp.get(al)
            if lp is not None and lp == 0 and auto_moved > 24:
                issues.append("moved in auto but no LEAVE pts")
            grade = "A" if not issues else ("B" if len(issues) == 1 and "identity weak" not in issues[0] else "C")
            out.append(dict(match=mid, team=t, alliance=al, seen_frac=round(seen, 2), off_field_frac=round(off, 3),
                            jumps=tele, corrected_frac=round(corrected, 3), identity_conf=round(conf, 2) if conf == conf else None,
                            auto_moved_in=round(auto_moved, 1), alliance_makes=al_makes, alliance_tips=al_tips,
                            alliance_balls_expected=expected, calibrated_makes=cal_makes,
                            grade=grade, issues="; ".join(issues + notes)))
    return out


def build(matches_dir="data/matches", scouting_dir="data/scouting"):
    rp, q = [], []
    off_p = Path(scouting_dir) / "official_results.csv"
    off = pd.read_csv(off_p) if off_p.exists() else pd.DataFrame()
    for run in sorted(Path(matches_dir).glob("*_full")):
        mid = run.name[:-5]
        r = match_rp(run, mid); rp += r
        q += match_quality(run, mid, r, off[off.match == mid] if len(off) else off)
    sd = Path(scouting_dir); sd.mkdir(parents=True, exist_ok=True)
    rp = pd.DataFrame(rp)
    off_p = sd / "official_results.csv"   # ingest.results_screen: the real final, breakdown and RP
    if off_p.exists() and len(rp):
        off = pd.read_csv(off_p)[["match", "alliance", "score", "leave_park", "hive", "flower", "garden", "foul",
                                   "rp_total", "rank1", "rank2", "sum_ok"]]
        off = off.rename(columns={c: "off_" + c for c in off.columns if c not in ("match", "alliance")})
        rp = rp.merge(off, on=["match", "alliance"], how="left")
        if "tips" in rp:
            rem = (rp.off_hive - 20 * rp.tips) / 2
            rp["balls_left_in_cells"] = rem.where(rem >= 0)
            rp["tips_consistent"] = (rem >= 0) & (rem == rem.round()) & (rem <= 40)
        rp["rp"] = rp.off_rp_total.fillna(rp.get("rp_total_est"))
        rp["rp_source"] = np.where(rp.off_rp_total.notna(), "official", "score bar est")
    elif len(rp):
        rp["rp"] = rp.get("rp_total_est"); rp["rp_source"] = "score bar est"
    rp.to_csv(sd / "all_rp.csv", index=False)
    rp = rp.to_dict("records")
    pd.DataFrame(q).to_csv(sd / "all_quality.csv", index=False)
    return pd.DataFrame(rp), pd.DataFrame(q)


if __name__ == "__main__":
    a, b = build()
    pd.set_option("display.width", 220)
    print(a.to_string(index=False)); print(b.to_string(index=False))
