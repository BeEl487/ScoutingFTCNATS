"""Match preview: scouting sheet on the opponents (and partner) of OUR upcoming matches.

python -m reports.match_preview [--xlsx X] [--scouting-dir D] [--watch SECONDS]

Schedule: data/scouting/our_schedule.csv (match,red1,red2,blue1,blue2). Matches already in official_results.csv
are skipped as "played" unless they are listed in the schedule file without results. Missing file -> template written.
Re-reads all_*.csv on every run. Writes the 'Upcoming' tab plus data/scouting/previews/<match>.md|png.
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from reports import competition_sheet as CS

OUR = 11143
TAB = "Upcoming"
SCHED_COLS = ["match", "red1", "red2", "blue1", "blue2"]
COLS = [("Match", "@"), ("Role", "@"), ("Team", "0"), ("Team name", "@"), ("OPR", "0.0"), ("npOPR", "0.0"),
        ("Accuracy", "0%"), ("Makes / match", "0.0"), ("Avg auto points", "0.0"), ("Avg spin-up (s)", "0.00"),
        ("Avg burst (s)", "0.00"), ("Avg total shooting time (s)", "0.00"), ("Balls / session", "0.0"),
        ("Cycle (s)", "0.0"), ("Defense (s)", "0.0"), ("Tendency", "@"), ("Zone centroid distance", "0"),
        ("Zone area", "0"), ("Scoring position", "@"), ("Auto paths", "@"), ("Data grade", "@"),
        ("Threat", "@"), ("Counter", "@")]


def _rd(sd, name):
    return CS._read_csv(Path(sd) / name)


def load_schedule(sd, our=OUR):
    """Returns (schedule df, played set, note). Creates a template if the file is missing."""
    p = Path(sd) / "our_schedule.csv"
    res = _rd(sd, "official_results.csv")
    played = set()
    if len(res):
        for _, g in res.groupby("match"):
            played.add(str(g["match"].iat[0]))
    sq = Path(sd) / "schedule_qual.csv"   # from ingest.ftc_events_fetch: official played flags
    if sq.exists():
        q = pd.read_csv(sq, dtype=str)
        played |= set(q[q.played == "True"].match)
    if not p.exists():
        rows = []
        if len(res):   # infer matches we played (template for the user to extend with upcoming ones)
            for m, g in res.groupby("match", sort=False):
                ours = g[(g.team1.astype(str) == str(our)) | (g.team2.astype(str) == str(our))]
                if len(ours):
                    r = g[g.alliance == "red"].iloc[0]; b = g[g.alliance == "blue"].iloc[0]
                    rows.append([m, r.team1, r.team2, b.team1, b.team2])
        df = pd.DataFrame(rows, columns=SCHED_COLS)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        return df, played, f"template written to {p} ({len(df)} played matches inferred; add upcoming ones)"
    return pd.read_csv(p, dtype=str).fillna(""), played, ""


def _f(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def team_stats(sd):
    """{team: dict} from the all_*.csv files (re-read every call)."""
    summ, shots = _rd(sd, "all_robot_summary.csv"), _rd(sd, "all_shots.csv")
    strat, prof = _rd(sd, "all_strategy.csv"), _rd(sd, "all_team_profile.csv")
    qual, zones = _rd(sd, "all_quality.csv"), _rd(sd, "zones/zones.csv")
    sess = _rd(sd, "all_shooting_sessions.csv")
    names = CS._team_names(sd)
    try:
        from reports.autos_sheet import _auto_points
        ppb = _auto_points()
    except Exception:
        ppb = None
    out = {}
    teams = set()
    for d in (summ, strat, prof, qual):
        if len(d):
            teams |= {CS._team_key(t) for t in d["team"]}
    teams.discard("?")
    for t in teams:
        r = {"name": names.get(t, "")}
        if len(summ):
            s = summ[summ.team.map(CS._team_key) == t]
            r["matches"] = len(s)
            sh, mk = s.shots.sum(), s.makes.sum()
            r["acc"] = mk / sh if sh else None
            r["makes_pm"] = mk / len(s) if len(s) else None
            if ppb is not None and "auto_shots" in s and len(shots):
                a = shots[(shots.period == "auto") & (shots.team.map(CS._team_key) == t) & (shots.made.astype(str).str.lower() == "true")]
                r["auto_pts"] = len(a) * ppb / len(s) if len(s) else None
            for k, c in (("spin", "spinup_avg_s"), ("burst", "burst_avg_s"), ("total", "shoot_total_avg_s"), ("bps", "balls_per_session")):
                r[k] = _f(s[c].mean()) if c in s else None
        if len(sess):   # fall back to raw sessions if the summary lacks values
            g = sess[sess.team.map(CS._team_key) == t]
            if len(g) and r.get("spin") is None:
                r["spin"], r["burst"], r["total"] = float(g.spinup_s.mean()), float(g.burst_s.mean()), float(g.total_s.mean())
        if len(strat):
            g = strat[strat.team.map(CS._team_key) == t]
            if len(g):
                r["cycle"] = _f(g.cycle_s.median()); r["defense"] = _f(g.defense_s.mean())
                r["near_opp"] = _f(g.near_opp_s.mean())
                if "makes" in g and r.get("acc") is None and g.shots.sum():
                    r["acc"] = g.makes.sum() / g.shots.sum()
        if len(prof):
            g = prof[prof.team.map(CS._team_key) == t]
            if len(g):
                r["opr"], r["npopr"], r["role"] = _f(g.opr.iat[0]), _f(g.npopr.iat[0]), str(g.role.iat[0])
                for k in ("shoot_x_in", "shoot_y_in"):
                    r[k] = _f(g[k].iat[0])
        if len(qual):
            g = qual[qual.team.map(CS._team_key) == t]
            if len(g):
                n = g.grade.astype(str)
                f = {x: (n == x).mean() for x in "ABC"}
                r["grade"] = "A" if f["A"] >= .5 else ("C" if f["C"] >= .5 else "B")
        if len(zones):
            g = zones[zones.team.map(CS._team_key) == t]
            if len(g) and pd.notna(g.area.iat[0]):
                r["zone_area"], r["zone_cd"] = _f(g.area.iat[0]), _f(g.centroid_dist.iat[0])
                r["zone_xy"] = (_f(g.cx.iat[0]), _f(g.cy.iat[0]))
        r["zone_png"] = Path(sd) / "zones" / f"{t}.png"
        r["autos"] = sorted((Path(sd) / "autos").glob(f"{t}_auto*.png")) if (Path(sd) / "autos").exists() else []
        out[t] = r
    return out


def tendency(r):
    d = r.get("defense") or 0
    near = r.get("near_opp") or 0
    if r.get("defense") is None and r.get("makes_pm") is None:
        return "unknown"
    if d >= 15 or near >= 30:
        return "defence-heavy"
    if (r.get("makes_pm") or 0) >= 8 and d < 8:
        return "offence"
    return "mixed"


def position(r):
    if r.get("zone_xy"):
        x, y = r["zone_xy"]
        return f"({x:.0f},{y:.0f}) in, {r['zone_cd']:.0f} in from goal"
    if r.get("shoot_x_in") is not None:
        return f"~({r['shoot_x_in']:.0f},{r['shoot_y_in']:.0f}) in"
    return "no data"


def threat_counter(r):
    """Short plain-text threat + suggested counter for one opponent."""
    if r.get("matches") is None and r.get("opr") is None:
        return "No data yet.", "Watch their first matches / ask the team."
    th, ct = [], []
    sc = r.get("npopr") or r.get("opr")
    if sc is not None:
        th.append(f"{sc:.0f} npOPR")
    acc, mk = r.get("acc"), r.get("makes_pm")
    if mk is not None:
        th.append(f"{mk:.0f} makes/match" + (f" at {acc:.0%}" if acc is not None else ""))
    if (r.get("total") or 99) <= 3.0:
        th.append("fast shooter"); ct.append("contest their shooting spot early")
    if r.get("auto_pts") and r["auto_pts"] >= 15:
        th.append(f"strong auto (~{r['auto_pts']:.0f} pts)"); ct.append("keep clear of their auto path")
    t = tendency(r)
    if t == "defence-heavy":
        th.append("plays defence"); ct.append("avoid contact lanes, shoot from the far zone")
    elif t == "offence":
        ct.append("race them on cycles or defend their zone")
    if r.get("zone_cd") is not None and r["zone_cd"] <= 100:
        th.append("shoots from close"); ct.append("block the close shooting zone")
    if acc is not None and acc < 0.45:
        th.append("inaccurate")
    if r.get("grade") == "C":
        th.append("(low data quality)")
    return ", ".join(th) + ".", ("; ".join(ct) or "No special counter; play our game.").capitalize() + "."


def alliance_rows(match, sched_row, stats, our=OUR):
    teams = [(c, str(sched_row[c]).strip()) for c in ("red1", "red2", "blue1", "blue2") if str(sched_row[c]).strip()]
    ours = next((c for c, t in teams if t == str(our)), None)
    side = ours[:-1] if ours else "red"
    rows = []
    for c, t in teams:
        role = "us" if t == str(our) else ("partner" if c.startswith(side) else "opponent")
        r = dict(stats.get(CS._team_key(t), {})); r.update(team=t, role=role, match=match)
        r["threat"], r["counter"] = threat_counter(r) if role != "us" else ("", "")
        rows.append(r)
    order = {"us": 0, "partner": 1, "opponent": 2}
    return sorted(rows, key=lambda r: order[r["role"]])


def _cells(r):
    g = r.get
    return [r["match"], r["role"], int(r["team"]) if str(r["team"]).isdigit() else r["team"], g("name"), g("opr"), g("npopr"), g("acc"),
            g("makes_pm"), g("auto_pts"), g("spin"), g("burst"), g("total"), g("bps"), g("cycle"), g("defense"),
            tendency(r), g("zone_cd"), g("zone_area"), position(r), f"{len(g('autos', []))} routes", g("grade"),
            r["threat"], r["counter"]]


def _n(v, d=1):
    return "n/a" if v is None else f"{v:.{d}f}"


def write_md(path, match, rows):
    L = [f"# Preview {match}", ""]
    for r in rows:
        L += [f"## {r['role'].upper()}: {r['team']} {r.get('name') or ''}".rstrip(),
              f"- npOPR/OPR: {_n(r.get('npopr'))} / {_n(r.get('opr'))}; accuracy: {r['acc']:.0%}" if r.get("acc") is not None else
              f"- npOPR/OPR: {_n(r.get('npopr'))} / {_n(r.get('opr'))}; accuracy: n/a",
              f"- Scoring position: {position(r)}; tendency: {tendency(r)}; data grade: {r.get('grade', 'n/a')}",
              f"- Shoot time (s): spin-up {_n(r.get('spin'),2)}, burst {_n(r.get('burst'),2)}, total {_n(r.get('total'),2)}, balls/session {_n(r.get('bps'))}; cycle {_n(r.get('cycle'))}",
              f"- Auto: {len(r.get('autos', []))} routes, ~{r.get('auto_pts') or 0:.0f} pts/match"]
        if r["role"] != "us":
            L += [f"- **Threat:** {r['threat']}", f"- **Counter:** {r['counter']}"]
        L.append("")
    Path(path).write_text("\n".join(L), encoding="utf-8")


def write_png(path, match, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    n = len(rows)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 7.5), squeeze=False)
    for j, r in enumerate(rows):
        a = ax[0][j]; a.axis("off")
        col = {"us": "#1b7f3b", "partner": "#1f5fbf", "opponent": "#b32020"}[r["role"]]
        txt = f"{r['role'].upper()} {r['team']}\n{r.get('name') or ''}\n"
        txt += f"npOPR {r.get('npopr') or 0:.0f}  OPR {r.get('opr') or 0:.0f}\n"
        txt += (f"acc {r['acc']:.0%}  " if r.get("acc") is not None else "") + f"grade {r.get('grade', '?')}\n{tendency(r)}\n"
        txt += f"zone {position(r)}\n"
        import textwrap
        txt += "\n".join(textwrap.wrap(r["threat"], 34)) + "\n\n" + "\n".join(textwrap.wrap(r["counter"], 34))
        a.text(0, 1, txt, va="top", fontsize=8, color="black", wrap=True)
        a.set_title(f"{match}", color=col, fontsize=9)
        b = ax[1][j]; b.axis("off")
        if Path(r.get("zone_png", "")).exists():
            b.imshow(mpimg.imread(r["zone_png"]))
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def build_previews(xlsx=None, scouting_dir="data/scouting", our=OUR, only_upcoming=True, render=True):
    sd = Path(scouting_dir)
    sched, played, note = load_schedule(sd, our)
    stats = team_stats(sd)
    out = Path(sd) / "previews"; out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for _, s in sched.iterrows():
        m = str(s["match"]).strip()
        if not m or (only_upcoming and m in played):
            continue
        rows = alliance_rows(m, s, stats, our)
        all_rows += rows
        write_md(out / f"{m}.md", m, rows)
        if render:
            try:
                write_png(out / f"{m}.png", m, rows)
            except Exception as e:
                print("png failed", m, repr(e))
    xlsx = Path(xlsx) if xlsx else CS.default_xlsx(sd)
    CS.update_workbook(xlsx, str(sd)) if not xlsx.exists() else None
    wb = load_workbook(xlsx)
    if TAB in wb.sheetnames:
        del wb[TAB]
    ws = wb.create_sheet(TAB)
    ws.append([h for h, _ in COLS])
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in all_rows:
        ws.append([CS._num(v) for v in _cells(r)])
    for j, (h, f) in enumerate(COLS, 1):
        for (c,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
            c.number_format = f
        ws.column_dimensions[get_column_letter(j)].width = 60 if h in ("Threat", "Counter") else max(10, min(30, len(h) + 3))
    CS._colour(ws, CS._thresholds())
    ws.freeze_panes = "D2"
    wb.save(xlsx)
    return {"rows": all_rows, "xlsx": xlsx, "note": note, "dir": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xlsx"); ap.add_argument("--scouting-dir", default="data/scouting")
    ap.add_argument("--team", type=int, default=OUR)
    ap.add_argument("--include-played", action="store_true", help="also preview matches already in official_results.csv")
    ap.add_argument("--watch", type=float, default=0, help="re-run when all_shots.csv changes; poll every SECONDS")
    a = ap.parse_args(argv)
    sp = Path(a.scouting_dir) / "all_shots.csv"
    last = None
    while True:
        mt = sp.stat().st_mtime if sp.exists() else None
        if last is None or mt != last:
            res = build_previews(a.xlsx, a.scouting_dir, a.team, not a.include_played)
            print(res["note"] or "", f"{len(res['rows'])} team rows -> {res['xlsx']} ({TAB}), {res['dir']}", flush=True)
            last = mt
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
