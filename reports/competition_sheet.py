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
    ("Team", "team", "0"), ("Matches", "matches", "0"),
    ("Total shots", "shots", "0"), ("Avg shots", "avg_shots", "0.0"),
    ("Makes", "makes", "0"), ("Misses", "misses", "0"), ("Accuracy", "acc", "0%"),
    ("Avg auto shots", "avg_auto_shots", "0.0"),
    ("Avg auto dist (in)", "avg_auto_dist", "0"), ("Avg teleop dist (in)", "avg_teleop_dist", "0"),
    ("Avg still before shot (s)", "avg_still", "0.00"),
    ("Avg spin-up (s)", "spinup", "0.00"), ("Avg burst (s)", "burst", "0.00"),
    ("Avg total shooting time (s)", "shoot_total", "0.00"), ("Balls / session", "balls_per_session", "0.0"),
    ("NO_MOVEMENT matches", "no_move", "0"), ("Last match", "last_match", "@"),
]
COMP_MANUAL = ["Notes", "Pick rank", "Manual adjust"]
LOG_MANUAL = ["Verified?", "Comment"]
WIDE = {"Notes": 40, "Comment": 40}

HEAD_FONT = Font(bold=True)
MANUAL_FILL = PatternFill("solid", fgColor="FFF2CC")   # pale yellow = typed by hand


def default_xlsx(scouting_dir="data/scouting"):
    d = Path(scouting_dir)
    user = d / "Scouting data.xlsx"
    return user if user.exists() else d / "scouting.xlsx"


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


def competition_rows(summ, shots, sess):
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
    manual = [h for h in hdr if h is not None and h not in computed_headers]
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


def _key_sheet(wb, th):
    if "Key" in wb.sheetnames:
        del wb["Key"]
    ws = wb.create_sheet("Key")
    ws.append(["Column", "Better when", "Green", "Yellow", "Red"])
    for c in ws[1]:
        c.font = HEAD_FONT
    for k, t in th.items():
        if t["dir"] == "flag":
            ws.append([k, "False", "False", "", "True (robot never moved)"]); continue
        hi = t["dir"] == "high"
        ws.append([k, "higher" if hi else "lower", (">= " if hi else "<= ") + str(t["green"]),
                   (">= " if hi else "<= ") + str(t["yellow"]), ("< " if hi else "> ") + str(t["yellow"])])
        ws.cell(ws.max_row, 3).fill = GREEN; ws.cell(ws.max_row, 4).fill = YELLOW; ws.cell(ws.max_row, 5).fill = RED
    ws.append([]); ws.append(["Thresholds live in configs/thresholds.yaml. Raw data: data/scouting/*.csv and data/matches/<match>_full/export/. This workbook is only a view."])
    ws.column_dimensions["A"].width = 30
    for L in "BCDE":
        ws.column_dimensions[L].width = 16


def update_workbook(xlsx_path=None, scouting_dir="data/scouting"):
    sd = Path(scouting_dir)
    xlsx_path = Path(xlsx_path) if xlsx_path else default_xlsx(sd)
    summ = _read_csv(sd / "all_robot_summary.csv")
    shots = _read_csv(sd / "all_shots.csv")
    sess = _read_csv(sd / "all_shooting_sessions.csv")

    if xlsx_path.exists():
        wb = load_workbook(xlsx_path, keep_vba=xlsx_path.suffix.lower() == ".xlsm")
        fresh = False
    else:
        wb = Workbook(); fresh = True

    # Competition
    comp_h = [h for h, _, _ in COMP_COLS]
    manual, keep = _read_manual(wb[COMP] if COMP in wb.sheetnames else None, set(comp_h), ["Team"])
    manual += [h for h in COMP_MANUAL if h not in manual]
    rows = competition_rows(summ, shots, sess)
    th = _thresholds()
    ws_c = _write_sheet(wb, COMP, comp_h, [f for _, _, f in COMP_COLS], [[r.get(k) for _, k, _ in COMP_COLS] for r in rows],
                        [(_team_key(r["team"]),) for r in rows], manual, keep, ["Team"], 0)
    _colour(ws_c, th)

    # Match log
    log_cols = list(summ.columns) if len(summ) else ["match", "team"]
    log_h = ["Match", "Team"] + [c for c in log_cols if c not in ("match", "team")]
    src = ["match", "team"] + [c for c in log_cols if c not in ("match", "team")]
    manual, keep = _read_manual(wb[LOG] if LOG in wb.sheetnames else None, set(log_h), ["Match", "Team"])
    manual += [h for h in LOG_MANUAL if h not in manual]
    if len(summ):
        s = summ.iloc[sorted(range(len(summ)), key=lambda i: (_match_key(summ.match.iat[i]), str(summ.team.iat[i])))]
        data = [[_num(v) for v in r] for r in s[src].itertuples(index=False)]
        keys = [(str(m).strip(), _team_key(t)) for m, t in zip(s.match, s.team)]
    else:
        data, keys = [], []
    fm = ["@", "0"] + ["General"] * (len(log_h) - 2)
    ws_l = _write_sheet(wb, LOG, log_h, fm, data, keys, manual, keep, ["Match", "Team"], 1)
    _colour(ws_l, th)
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
