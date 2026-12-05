"""Competition-wide scouting tabs in an Excel workbook, safe to re-run after every match.

Owns exactly two sheets: "Competition" (one row per team, all matches) and "Match log" (one row per
match x team). Every other sheet in the workbook is left alone. Columns the user adds or fills in by
hand survive updates: in "Competition" they are matched by team, in "Match log" by (match, team).
Any column whose header is not one of the computed columns counts as a manual column.

Reads data/scouting/all_robot_summary.csv, all_shots.csv and all_shooting_sessions.csv (optional).

    python -m reports.competition_sheet [--xlsx PATH] [--scouting-dir DIR]

Default workbook: data/scouting/Scouting data.xlsx if it exists, else data/scouting/scouting.xlsx.
Note: openpyxl drops charts/images/pivot tables in a workbook it re-saves; keep those in a
separate file.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

COMP, LOG = "Competition", "Match log"

# (header, key in the computed row, number format)
COMP_COLS = [
    ("Team", "team", "0"), ("Team name", "name", "@"), ("Rank", "rank", "0"), ("Matches", "matches", "0"), ("Avg alliance score", "avg_score", "0"),
    ("Total shots", "shots", "0"), ("Avg shots", "avg_shots", "0.0"),
    ("Makes (in)", "makes", "0"), ("Misses (out)", "misses", "0"), ("Accuracy", "acc", "0%"),
    ("Guessed makes", "inferred", "0"), ("Calibrated makes / match", "cal_makes", "0.0"), ("Avg RP", "avg_rp", "0.0"), ("Avg alliance TIPs", "avg_tips", "0.0"),
    ("Avg auto shots", "avg_auto_shots", "0.0"),
    ("Avg auto dist (in)", "avg_auto_dist", "0"), ("Avg teleop dist (in)", "avg_teleop_dist", "0"),
    ("Avg still before shot (s)", "avg_still", "0.00"),
    ("Avg spin-up (s)", "spinup", "0.00"), ("Avg burst (s)", "burst", "0.00"),
    ("Avg total shooting time (s)", "shoot_total", "0.00"), ("Balls / session", "balls_per_session", "0.0"),
    ("NO_MOVEMENT matches", "no_move", "0"), ("Data OK", "data_ok", "0%"), ("Last match", "last_match", "@"),
]
# computed columns that were renamed/removed: never carry them over as if they were typed by hand
RETIRED = {"Screenshots", "Makes", "Misses", "Avg RP (est)", "Est points / match", "alliance_bar_score", "alliance_rp_est"}
COMP_MANUAL = ["Notes", "Pick rank", "Manual adjust"]
LOG_MANUAL = ["Verified?", "Comment"]
WIDE = {"Notes": 40, "Comment": 40}

HEAD_FONT = Font(bold=True)
MANUAL_FILL = PatternFill("solid", fgColor="FFF2CC")   # pale yellow = typed by hand


def default_xlsx(scouting_dir="data/scouting"):
    d = Path(scouting_dir)
    user = d / "Scouting data.xlsx"
    return user if user.exists() else d / "scouting.xlsx"


def _team_names(sd):
    """Team names from <scouting dir>/team_names.csv (columns team,name); fill it in by hand or from the API."""
    p = Path(sd) / "team_names.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p, dtype=str).fillna("")
    return {t.strip(): n.strip() for t, n in zip(d["team"], d["name"]) if n.strip()}


def _match_key(m):
    m = str(m)
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", m)]


def _num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _team_key(v):
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return str(v).strip() if v is not None else ""


def _read_csv(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()


def _truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def competition_rows(summ, shots, sess, rp=None, qual=None):
    rows = []
    if summ.empty:
        return rows
    for team, d in summ.groupby("team"):
        n = d.match.nunique()
        shots_n, makes = int(d.shots.sum()), int(d.makes.sum())
        r = dict(team=int(team) if str(team).isdigit() else team, matches=n, shots=shots_n,
                 avg_shots=shots_n / n, makes=makes, misses=int(d.misses.sum()),
                 acc=(makes / shots_n) if shots_n else None,
                 avg_auto_shots=d.auto_shots.mean(), avg_auto_dist=d.dist_auto_in.mean(),
                 avg_teleop_dist=d.dist_teleop_in.mean(),
                 no_move=int(_truthy(d.NO_MOVEMENT).sum()) if "NO_MOVEMENT" in d else 0,
                 last_match=max(d.match.astype(str), key=_match_key))
        if len(shots) and "inferred" in shots:
            r["inferred"] = int((shots[shots.team.astype(str) == str(team)].inferred.astype(str).str.lower() == "true").sum())
        if rp is not None and len(rp) and "rp" in rp:
            al = dict(zip(d.match, d.alliance)) if "alliance" in d else {}
            m = rp[[(mm, aa) in al.items() for mm, aa in zip(rp.match, rp.alliance)]]
            r["avg_rp"] = m.rp.mean() if len(m) else None
            r["avg_tips"] = m.tips.mean() if len(m) and "tips" in m else None
            if "off_score" in m and m.off_score.notna().any():
                r["avg_score"] = m.off_score.mean()
        off_p = Path("data/scouting/official_results.csv")
        if off_p.exists():
            o = pd.read_csv(off_p)
            o = pd.concat([o.rename(columns={"team1": "t", "rank1": "rk"}), o.rename(columns={"team2": "t", "rank2": "rk"})])
            o = o[o.t.astype(str) == str(team)]
            if len(o):
                r["rank"] = o.sort_values("match", key=lambda x: x.map(_match_key)).rk.iloc[-1]
        if qual is not None and len(qual):
            q = qual[qual.team.astype(str) == str(team)]
            r["data_ok"] = q.grade.isin(["A", "B"]).mean() if len(q) else None
            if len(q) and "calibrated_makes" in q and q.calibrated_makes.notna().any():
                r["cal_makes"] = q.calibrated_makes.mean()
        st = shots[shots.team == team].still_s.dropna() if len(shots) and "still_s" in shots else pd.Series(dtype=float)
        r["avg_still"] = st.mean() if len(st) else (d.still_med_s.mean() if "still_med_s" in d else None)
        se = sess[sess.team == team] if len(sess) and "team" in sess else pd.DataFrame()
        if len(se):   # session-weighted over every shooting session seen
            r.update(spinup=se.spinup_s.mean(), burst=se.burst_s.mean(), shoot_total=se.total_s.mean(),
                     balls_per_session=se.shots.mean())
        elif "sessions" in d and d.sessions.fillna(0).sum() > 0:   # fall back to per-match averages
            w = d.sessions.fillna(0)
            wa = lambda c: (d[c] * w).sum() / w.sum() if c in d else None
            r.update(spinup=wa("spinup_avg_s"), burst=wa("burst_avg_s"), shoot_total=wa("shoot_total_avg_s"),
                     balls_per_session=wa("balls_per_session"))
        rows.append({k: _num(v) for k, v in r.items()})
    rows.sort(key=lambda r: (-(r["acc"] if r["acc"] is not None else -1), -r["makes"]))
    return rows


def _read_manual(ws, computed_headers, key_headers):
    """Return (manual header order, {key: {header: value}}) from an existing owned sheet."""
    if ws is None or ws.max_row < 1:
        return [], {}
    hdr = [c.value for c in ws[1]]
    idx = {h: i for i, h in enumerate(hdr) if h is not None}
    manual = [h for h in hdr if h is not None and h not in computed_headers and h not in RETIRED]
    if any(k not in idx for k in key_headers):
        return manual, {}
    keep = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row is None or all(v is None for v in row):
            continue
        key = tuple(_team_key(row[idx[k]]) if k == "Team" else str(row[idx[k]]).strip() for k in key_headers)
        vals = {h: row[idx[h]] for h in manual if idx[h] < len(row) and row[idx[h]] is not None}
        if vals:
            keep[key] = vals
    return manual, keep


def _write_sheet(wb, name, headers, fmts, data_rows, keys, manual, keep, key_headers, pos):
    if name in wb.sheetnames:
        pos = wb.sheetnames.index(name)
        del wb[name]
    ws = wb.create_sheet(name, pos)
    all_h = headers + manual
    ws.append(all_h)
    for c in ws[1]:
        c.font = HEAD_FONT
    seen = set()
    for vals, key in zip(data_rows, keys):
        m = keep.get(key, {})
        ws.append(list(vals) + [m.get(h) for h in manual])
        seen.add(key)
    for key, m in keep.items():          # manual notes for a key with no data any more: keep them
        if key not in seen:
            base = [None] * len(headers)
            for kh, kv in zip(key_headers, key):
                base[headers.index(kh)] = int(kv) if kv.isdigit() and kh == "Team" else kv
            ws.append(base + [m.get(h) for h in manual])
    for j, f in enumerate(fmts, 1):
        for (c,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
            c.number_format = f
    for j, h in enumerate(all_h, 1):
        L = get_column_letter(j)
        ws.column_dimensions[L].width = WIDE.get(h, max(10, min(30, len(str(h)) + 3)))
        if h in manual:
            ws.cell(1, j).fill = MANUAL_FILL
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(all_h))}{max(ws.max_row, 1)}"
    return ws


GREEN, YELLOW, RED = (PatternFill("solid", fgColor=c, bgColor=c) for c in ("C6EFCE", "FFEB9C", "FFC7CE"))


def _thresholds(path="configs/thresholds.yaml"):
    import yaml
    p = Path(path)
    return yaml.safe_load(open(p)) if p.exists() else {}


def _colour(ws, th):
    """Conditional formatting (survives the Excel tab copy, recolours live if the user edits values)."""
    from openpyxl.formatting.rule import CellIsRule, FormulaRule
    for j, c in enumerate(ws[1], 1):
        t = th.get(c.value)
        if not t or ws.max_row < 2:
            continue
        L = get_column_letter(j); rng = f"{L}2:{L}{ws.max_row}"
        if t["dir"] == "grade":   # A/B/C text
            for v, fill in (("A", GREEN), ("B", YELLOW), ("C", RED)):
                ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{L}2="{v}"'], fill=fill))
            continue
        if t["dir"] == "flag":
            ws.conditional_formatting.add(rng, FormulaRule(formula=[f'OR({L}2=TRUE,{L}2="True",{L}2="TRUE")'], fill=RED))
            ws.conditional_formatting.add(rng, FormulaRule(formula=[f'OR({L}2=FALSE,{L}2="False",{L}2="FALSE")'], fill=GREEN))
            continue
        g, y = t["green"], t["yellow"]
        blank = FormulaRule(formula=[f'ISBLANK({L}2)'], stopIfTrue=True)
        ws.conditional_formatting.add(rng, blank)
        if t["dir"] == "high":
            ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThanOrEqual", formula=[str(g)], fill=GREEN, stopIfTrue=True))
            ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThanOrEqual", formula=[str(y)], fill=YELLOW, stopIfTrue=True))
            ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=[str(y)], fill=RED))
        else:
            ws.conditional_formatting.add(rng, CellIsRule(operator="lessThanOrEqual", formula=[str(g)], fill=GREEN, stopIfTrue=True))
            ws.conditional_formatting.add(rng, CellIsRule(operator="lessThanOrEqual", formula=[str(y)], fill=YELLOW, stopIfTrue=True))
            ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=[str(y)], fill=RED))


PICKS_NOTE = ""
PICK_COLS = [("Team", "team", "0"), ("Team name", "name", "@"), ("Pick score", "pick_score", "0.0"), ("Role", "role", "@"), ("Matches", "matches", "0"),
             ("npOPR", "npopr", "0.0"), ("OPR", "opr", "0.0"), ("Est points / match (video)", "est_points", "0.0"), ("Points spread (sd)", "est_points_sd", "0.0"),
             ("Makes / match", "makes", "0.0"), ("Defense (s)", "defense_s", "0.0"), ("Cycle (s)", "cycle_s", "0.0"),
             ("Auto start vs us", "auto_clash", "@"), ("Shooting spot vs us", "shoot_overlap", "@"),
             ("Auto start x,y (in)", "auto_xy", "@"), ("Shoot from x,y (in)", "shoot_xy", "@"), ("Data OK ", "data_ok", "0%")]


def _picks_sheet(wb, sd, th):
    """Picks: partners ranked for our team (configs/biobuzz.yaml our_team). Manual columns are kept."""
    try:
        from reports.strategy import build as sbuild, _our_team
        _, pr = sbuild(str(sd))
    except Exception as e:
        print("strategy failed:", repr(e)); return
    if not len(pr):
        return
    pr = pr.reset_index().rename(columns={"index": "team"})
    _nm = _team_names(sd)
    pr["name"] = [_nm.get(str(t).strip()) for t in pr["team"]]
    pr["auto_xy"] = [f"{x:.0f}, {y:.0f}" if x == x and y == y else "" for x, y in zip(pr.auto_start_x_in, pr.auto_start_y_in)]
    pr["shoot_xy"] = [f"{x:.0f}, {y:.0f}" if x == x and y == y else "" for x, y in zip(pr.shoot_x_in, pr.shoot_y_in)]
    for c in ("auto_clash", "shoot_overlap", "data_ok"):
        if c not in pr:
            pr[c] = None
    h = [a for a, _, _ in PICK_COLS]
    ws_old = wb["Picks"] if "Picks" in wb.sheetnames else None
    manual, keep = _read_manual(ws_old, set(h), ["Team"])
    manual += [m for m in ("Our notes", "Do not pick?") if m not in manual]
    rows = [[_num(r.get(k)) for _, k, _ in PICK_COLS] for r in pr.to_dict("records")]
    ws = _write_sheet(wb, "Picks", h, [f for _, _, f in PICK_COLS], rows, [(_team_key(r[0]),) for r in rows], manual, keep,
                      ["Team"], 1)
    global PICKS_NOTE
    PICKS_NOTE = (f"Picks: partners for {_our_team()}, ranked. Pick score = npOPR (official scores, no fouls; video estimate if no OPR yet) + 10 x consistency - 8 if same "
                  "auto start as us - 5 if same shooting spot + 5 if they defend. Auto starts are alliance-relative (blue "
                  "mirrored). Est points = 2 per make + share of alliance TIP points + 3 for leaving in auto. All from video: "
                  "check Data OK and the Match log before trusting a number.")
    _colour_rows_from(ws, th, header_row=1)


def _colour_rows_from(ws, th, header_row):
    from openpyxl.formatting.rule import CellIsRule, FormulaRule
    for j, c in enumerate(ws[header_row], 1):
        t = th.get(c.value)
        if not t:
            continue
        L = get_column_letter(j); a = header_row + 1; rng = f"{L}{a}:{L}{ws.max_row}"
        if t["dir"] == "text":
            ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{L}{a}="{t["good"]}"'], fill=GREEN))
            ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{L}{a}="{t["bad"]}"'], fill=RED))
            continue
        ws.conditional_formatting.add(rng, FormulaRule(formula=[f'ISBLANK({L}{a})'], stopIfTrue=True))
        op_g, op_r = ("greaterThanOrEqual", "lessThan") if t["dir"] == "high" else ("lessThanOrEqual", "greaterThan")
        ws.conditional_formatting.add(rng, CellIsRule(operator=op_g, formula=[str(t["green"])], fill=GREEN, stopIfTrue=True))
        ws.conditional_formatting.add(rng, CellIsRule(operator=op_g, formula=[str(t["yellow"])], fill=YELLOW, stopIfTrue=True))
        ws.conditional_formatting.add(rng, CellIsRule(operator=op_r, formula=[str(t["yellow"])], fill=RED))


def _link_screens(ws, sd):
    """Append a 'Screenshots' column whose cells link to data/scouting/screenshots/<match> (frames, auto paths,
    shot map, official results screen)."""
    root = (Path(sd) / "screenshots").resolve()
    col = ws.max_column + 1
    ws.cell(1, col).value = "Screenshots"; ws.cell(1, col).font = HEAD_FONT
    ws.column_dimensions[get_column_letter(col)].width = 14
    for r in range(2, ws.max_row + 1):
        m = ws.cell(r, 1).value
        d = root / str(m)
        if m and d.exists():
            win = str(d)
            if win.startswith("/mnt/"):   # WSL path -> Windows path for Excel
                win = win[5].upper() + ":" + win[6:].replace("/", "\\")
            c = ws.cell(r, col); c.value = "open"; c.hyperlink = win; c.style = "Hyperlink"


def _key_sheet(wb, th):
    if "Key" in wb.sheetnames:
        del wb["Key"]
    ws = wb.create_sheet("Key")
    ws.append(["Column", "Better when", "Green", "Yellow", "Red"])
    for c in ws[1]:
        c.font = HEAD_FONT
    for k, t in th.items():
        if t["dir"] == "text":
            ws.append([k, t["good"], t["good"], "", t["bad"]])
            ws.cell(ws.max_row, 3).fill = GREEN; ws.cell(ws.max_row, 5).fill = RED
            continue
        if t["dir"] == "grade":
            ws.append([k, "A", "A (all checks pass)", "B (one issue)", "C (several / identity weak)"])
            ws.cell(ws.max_row, 3).fill = GREEN; ws.cell(ws.max_row, 4).fill = YELLOW; ws.cell(ws.max_row, 5).fill = RED
            continue
        if t["dir"] == "flag":
            ws.append([k, "False", "False", "", "True (robot never moved)"]); continue
        hi = t["dir"] == "high"
        ws.append([k, "higher" if hi else "lower", (">= " if hi else "<= ") + str(t["green"]),
                   (">= " if hi else "<= ") + str(t["yellow"]), ("< " if hi else "> ") + str(t["yellow"])])
        ws.cell(ws.max_row, 3).fill = GREEN; ws.cell(ws.max_row, 4).fill = YELLOW; ws.cell(ws.max_row, 5).fill = RED
    ws.append([])
    if PICKS_NOTE:
        ws.append([PICKS_NOTE])
    ws.append(["Data grade: A = all plausibility checks pass, B = one issue, C = several issues or weak identity. "
               "Guessed makes = balls that vanished behind a hive (not seen falling back out) or implied by a hive TIP."])
    ws.append(["RP (est) is read from the broadcast score bar: TIPs (+20) give Pollinator RP (4 and 7 TIPs), +3/+5 jumps are "
               "LEAVE/PARK (Swarm RP >= 16), win/tie uses the bar score, which excludes pollen-in-cell points (added at rest)."])
    ws.append(["Thresholds live in configs/thresholds.yaml. Raw data: data/scouting/*.csv and data/matches/<match>_full/export/. This workbook is only a view."])
    ws.column_dimensions["A"].width = 30
    for L in "BCDE":
        ws.column_dimensions[L].width = 16

OV = "Overview"
OV_COLS = [
    ("Team", "team", "0"), ("Team name", "name", "@"), ("Rank", "rank", "0"), ("Matches", "matches", "0"),
    ("Total shoot time (s)", "shoot_time_total", "0.0"), ("Accuracy", "acc", "0%"),
    ("Total shots", "shots", "0"), ("Makes (in)", "makes", "0"),
    ("Avg makes / match", "avg_makes", "0.0"), ("Avg shots / match", "avg_shots", "0.0"),
    ("Avg shoot time / match (s)", "shoot_time_match", "0.0"), ("Avg shoot time / session (s)", "shoot_total", "0.00"),
    ("Calibrated makes / match", "cal_makes", "0.0"), ("Avg auto shots", "avg_auto_shots", "0.0"),
    ("Avg auto makes", "avg_auto_makes", "0.0"), ("Auto route", "auto_route", "@"), ("Auto end zone", "auto_end", "@"),
    ("Auto variety", "auto_variety", "@"), ("Avg alliance score", "avg_score", "0"), ("Avg RP", "avg_rp", "0.0"),
    ("Zone area", "zone_area", "0"), ("Zone centroid distance", "zone_cdist", "0"), ("Zone max distance", "zone_maxdist", "0"),
    ("Zone image", "zone_png", "@"),
    ("Data OK", "data_ok", "0%"),
]


def _auto_summary(sd):
    """{team: dict(route, end zone, variety)} from the tracked auto paths (no images rendered)."""
    out = {}
    try:
        from reports import autos_sheet as A
        tp = Path(sd) / "all_robot_track.csv"
        if not tp.exists():
            return out
        paths = A.extract_paths(pd.read_csv(tp))
        by = {}
        for (m, t), v in paths.items():
            by.setdefault(t, []).append((m, v["xy"]))
        for t, tp_ in by.items():
            cl = A.cluster_team(sorted(tp_))
            best = max(cl, key=lambda c: len(c["members"]))
            xy = tp_[best["rep"]][1]
            out[str(t)] = dict(route=A._route(xy).replace("drives to ", "").replace("stays in place", "stays"),
                               end=A._zone(*xy[-1]), variety=f"{len(cl)} route(s); main {len(best['members'])}/{len(tp_)} matches")
    except Exception as e:
        print("auto summary failed:", repr(e))
    return out


def _overview_sheet(wb, sd, th, rows, summ, sess, shots, names):
    autos = _auto_summary(sd)
    try:   # per-team shooting zone (reports.zones); PNGs go to <scouting dir>/zones/
        from reports import zones as Z
        zs = Z.build(shots, sd / "zones")
    except Exception as e:
        print("zones failed:", repr(e)); zs = {}
    out = []
    for r in rows:
        r = dict(r); t = str(r["team"]); n = max(r.get("matches") or 1, 1)
        r["name"] = names.get(t.strip())
        r["avg_makes"] = (r.get("makes") or 0) / n
        se = sess[sess.team.astype(str) == t] if len(sess) and "team" in sess else pd.DataFrame()
        if len(se):
            r["shoot_time_total"] = se.total_s.sum(); r["shoot_time_match"] = se.total_s.sum() / n
        d = summ[summ.team.astype(str) == t] if len(summ) else pd.DataFrame()
        if len(shots) and "period" in shots:
            a = shots[(shots.team.astype(str) == t) & (shots.period == "auto")]
            r["avg_auto_makes"] = int(a.made.astype(str).str.lower().eq("true").sum()) / n
        zi = zs.get(t.strip(), {}); z = zi.get("zone")
        if z:
            r["zone_area"], r["zone_cdist"], r["zone_maxdist"] = z["area"], z["centroid_dist"], z["max_dist"]
        r["zone_png"] = zi.get("png")
        a2 = autos.get(t, {})
        r["auto_route"], r["auto_end"], r["auto_variety"] = a2.get("route"), a2.get("end"), a2.get("variety")
        out.append(r)
    h = [a for a, _, _ in OV_COLS]
    manual, keep = _read_manual(wb[OV] if OV in wb.sheetnames else None, set(h), ["Team"])
    manual += [m for m in ("Notes",) if m not in manual]
    ws = _write_sheet(wb, OV, h, [f for _, _, f in OV_COLS], [[_num(r.get(k)) for _, k, _ in OV_COLS] for r in out],
                      [(_team_key(r["team"]),) for r in out], manual, keep, ["Team"], 1)
    ws.column_dimensions["B"].width = 26
    for L in ("P", "Q", "R"):
        ws.column_dimensions[L].width = 30
    zc = h.index("Zone image") + 1   # images would be dropped on re-save (see module note): link the PNG instead
    for row in ws.iter_rows(min_row=2, min_col=zc, max_col=zc):
        c = row[0]
        if c.value:
            c.hyperlink = str(Path(c.value).resolve()); c.value = "zone.png"; c.font = Font(color="0563C1", underline="single")
    _colour(ws, th)
    return out


TOP = "Top teams"
TOP_N = 12
# (header, key, number format); headers that appear in configs/thresholds.yaml are colour coded
TOP_COLS = [
    ("Rank", "rank", "0"), ("Team", "team", "0"), ("Team name", "name", "@"), ("Avg RP", "rp", "0.00"),
    ("OPR", "opr", "0.0"), ("DPR (pts)", "dpr", "0.0"), ("Accuracy", "acc", "0%"), ("Avg shots", "avg_shots", "0.0"),
    ("Makes / match", "avg_makes", "0.0"), ("Avg total shooting time (s)", "shoot_total", "0.00"), ("Cycle (s)", "cycle_s", "0.0"),
    ("Avg auto shots", "avg_auto_shots", "0.0"), ("Zone area", "zone_area", "0"), ("Avg alliance TIPs", "avg_tips", "0.0"),
    ("Data OK", "data_ok", "0%"), ("Matches scouted", "matches", "0"),
]


def top_teams_rows(rank_df, ov_rows, rating=None, profile=None, names=None, n=TOP_N):
    """Pure: the top-n teams of the official rankings joined with our per-team stats (None where we have none)."""
    stat = {str(r["team"]).strip(): r for r in ov_rows}
    rat = {} if rating is None or not len(rating) else {str(r.team): r for r in rating.itertuples()}
    prof = {} if profile is None or not len(profile) else {str(r.team): r for r in profile.itertuples()}
    out = []
    for r in rank_df.sort_values("rank").head(n).itertuples():
        t = str(r.team).strip()
        st, ra, pr = stat.get(t, {}), rat.get(t), prof.get(t)
        g = lambda o, k: _num(getattr(o, k, None)) if o is not None else None
        out.append(dict(rank=int(r.rank), team=int(t) if t.isdigit() else t, name=(names or {}).get(t),
                        rp=_num(r.avg_rp), opr=g(ra, "opr"), dpr=g(ra, "dpr"), acc=st.get("acc"), avg_shots=st.get("avg_shots"),
                        avg_makes=st.get("avg_makes"), shoot_total=st.get("shoot_total"), cycle_s=g(pr, "cycle_s"),
                        avg_auto_shots=st.get("avg_auto_shots"), zone_area=st.get("zone_area"), avg_tips=st.get("avg_tips"),
                        data_ok=st.get("data_ok"), matches=st.get("matches", 0)))
    return out


def _top_sheet(wb, sd, th, ov_rows, names):
    sd = Path(sd)
    rp = sd / "cmp_rankings.csv"
    if not rp.exists():
        return None
    rank_df = pd.read_csv(rp)
    if not len(rank_df):
        return None
    rd = lambda n: pd.read_csv(sd / n) if (sd / n).exists() else pd.DataFrame()
    rows = top_teams_rows(rank_df, ov_rows, rd("team_rating.csv"), rd("all_team_profile.csv"), names)
    if TOP in wb.sheetnames:
        del wb[TOP]
    ws = wb.create_sheet(TOP, 0)
    ws.append([h for h, _, _ in TOP_COLS])
    for r in rows:
        ws.append([r.get(k) for _, k, _ in TOP_COLS])
    for j, (h, _, f) in enumerate(TOP_COLS, 1):
        ws.cell(1, j).font = HEAD_FONT
        ws.column_dimensions[get_column_letter(j)].width = 26 if h == "Team name" else max(9, min(16, len(h) + 2))
        for (c,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
            c.number_format = f
    ws.row_dimensions[1].height = 45
    from openpyxl.styles import Alignment
    for c in ws[1]:
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "D2"
    _colour(ws, th)
    ws.append([])
    ws.append([f"Top {len(rows)} of the official rankings, refreshed {pd.Timestamp.now():%Y-%m-%d %H:%M}. Rank/RP from FTC Events; "
               "OPR/DPR from official scores; shot stats from video (blank = not scouted yet). Colours: configs/thresholds.yaml."])
    return ws


def update_workbook(xlsx_path=None, scouting_dir="data/scouting"):
    sd = Path(scouting_dir)
    xlsx_path = Path(xlsx_path) if xlsx_path else default_xlsx(sd)
    summ = _read_csv(sd / "all_robot_summary.csv")
    shots = _read_csv(sd / "all_shots.csv")
    sess = _read_csv(sd / "all_shooting_sessions.csv")
    try:   # RP from the score bar + plausibility grades (reports.match_quality)
        from reports.match_quality import build
        rp, qual = build(scouting_dir=str(sd))
    except Exception as e:
        print("match_quality failed:", repr(e)); rp, qual = pd.DataFrame(), pd.DataFrame()

    if xlsx_path.exists():
        wb = load_workbook(xlsx_path, keep_vba=xlsx_path.suffix.lower() == ".xlsm")
        fresh = False
    else:
        wb = Workbook(); fresh = True

    # Competition
    comp_h = [h for h, _, _ in COMP_COLS]
    manual, keep = _read_manual(wb[COMP] if COMP in wb.sheetnames else None, set(comp_h), ["Team"])
    manual += [h for h in COMP_MANUAL if h not in manual]
    rows = competition_rows(summ, shots, sess, rp, qual)
    names = _team_names(sd)
    for r in rows:
        r["name"] = names.get(str(r["team"]).strip())
    th = _thresholds()
    ws_c = _write_sheet(wb, COMP, comp_h, [f for _, _, f in COMP_COLS], [[r.get(k) for _, k, _ in COMP_COLS] for r in rows],
                        [(_team_key(r["team"]),) for r in rows], manual, keep, ["Team"], 0)
    _colour(ws_c, th)

    summ_all = summ
    # Match log (+ data grade/issues and the alliance's score-bar RP)
    if len(summ) and len(qual):
        summ = summ.merge(qual[["match", "team", "grade", "issues"] + (["calibrated_makes"] if "calibrated_makes" in qual else [])].astype({"team": str}).rename(
            columns={"grade": "data_grade", "issues": "data_issues"}), how="left",
            left_on=["match", summ.team.astype(str)], right_on=["match", "team"], suffixes=("", "_q"))
        summ = summ.drop(columns=[c for c in summ.columns if c.endswith("_q") or c == "key_1"])
    if len(summ) and len(rp) and "rp" in rp:
        keep_c = [c for c in ("match", "alliance", "off_score", "tips", "balls_left_in_cells", "rp", "rp_source") if c in rp]
        summ = summ.merge(rp[keep_c].rename(columns={"off_score": "alliance_score", "tips": "alliance_tips",
                                                     "balls_left_in_cells": "alliance_balls_left", "rp": "alliance_rp"}),
                          how="left", on=["match", "alliance"])
    log_cols = list(summ.columns) if len(summ) else ["match", "team"]
    if len(summ):
        summ["team_name"] = [names.get(str(t).strip()) for t in summ.team]
        log_cols = list(summ.columns)
    rest = [c for c in log_cols if c not in ("match", "team", "team_name")]
    log_h = ["Match", "Team", "Team name"] + rest
    src = ["match", "team", "team_name"] + rest
    manual, keep = _read_manual(wb[LOG] if LOG in wb.sheetnames else None, set(log_h), ["Match", "Team"])
    manual += [h for h in LOG_MANUAL if h not in manual]
    if len(summ):
        s = summ.iloc[sorted(range(len(summ)), key=lambda i: (_match_key(summ.match.iat[i]), str(summ.team.iat[i])))]
        data = [[_num(v) for v in r] for r in s[src].itertuples(index=False)]
        keys = [(str(m).strip(), _team_key(t)) for m, t in zip(s.match, s.team)]
    else:
        data, keys = [], []
    fm = ["@", "0", "@"] + ["General"] * (len(log_h) - 3)
    ws_l = _write_sheet(wb, LOG, log_h, fm, data, keys, manual, keep, ["Match", "Team"], 1)
    _link_screens(ws_l, sd)
    _colour(ws_l, th)
    ov_rows = _overview_sheet(wb, sd, th, rows, summ_all, sess, shots, names)
    _picks_sheet(wb, sd, th)
    try:
        _top_sheet(wb, sd, th, ov_rows or [], names)
    except Exception as e:
        print('top teams failed:', repr(e))
    _key_sheet(wb, th)

    if fresh and "Sheet" in wb.sheetnames and len(wb.sheetnames) > 2:
        del wb["Sheet"]
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_path)
    return xlsx_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xlsx", help="workbook to update (default: Scouting data.xlsx, else scouting.xlsx)")
    ap.add_argument("--scouting-dir", default="data/scouting")
    a = ap.parse_args()
    p = update_workbook(a.xlsx, a.scouting_dir)
    print(f"updated {COMP!r} and {LOG!r} in {p}")


if __name__ == "__main__":
    main()
