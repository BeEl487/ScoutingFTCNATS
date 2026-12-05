"""Qualification rundown: one row per match (all 63) with predicted/actual scores, win probability, OPR and DPR strength.

python -m reports.match_rundown [--xlsx X]   -> data/scouting/match_rundown.csv, team_rating.csv and, with --xlsx, the
'Rundown' and 'OPR / DPR' tabs. Scores for played matches are out-of-fold (that match left out of the fit), so
'actual vs predicted' is an honest hindsight check. Prediction model = the leave-one-match-out CV winner from
reports.rating (currently prior-shrunk OPR sum; defence is shown but only used if it improves CV MAE).
"""
import argparse
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from reports import rating as R

OUR = 11143
COLS = ["Match", "Status", "Red teams", "Blue teams", "Red pred", "Blue pred", "Red actual", "Blue actual", "Pred winner",
        "Win prob", "Actual winner", "Called right", "Red OPR sum", "Blue DPR (pts)", "Blue OPR sum", "Red DPR (pts)",
        "Red defence", "Blue defence", "Ours"]


def _th():
    from reports.competition_sheet import _thresholds
    return _thresholds()


def label(v, t):
    return "strong defence" if v >= t["green"] else ("weak defence" if v < t["yellow"] else "average")


def build(sd=R.D):
    tab, info, (m, prior) = R.ratings(sd)
    th = _th()
    sched = pd.read_csv(Path(sd) / "schedule_qual.csv")
    teams = info["teams"]; ix = {t: i for i, t in enumerate(teams)}
    nt = len(teams)
    names = tab.set_index("team").name.to_dict()
    o = tab.set_index("team").opr; d = tab.set_index("team").dpr
    lo = int(info["best_plain"][-1]) if info["best_plain"].startswith("prior_o") else 1
    use_d = info["use_def_pred"]
    sd_diff = sqrt(2) * info["resid_sd"]
    Ao, Ad, y, mid = R.design(m, ix)
    mi = {mm: k for k, mm in enumerate(m.match)}
    full_th = info["th_pred"]

    def pred(r, th_):
        a = np.zeros(nt); b = np.zeros(nt)
        for t in (r.red1, r.red2): a[ix[int(t)]] = 1
        for t in (r.blue1, r.blue2): b[ix[int(t)]] = 1
        po = th_[:nt]
        pdv = th_[nt:] if use_d else np.zeros(nt)
        return a @ po - b @ pdv, b @ po - a @ pdv

    rows = []
    for r in sched.itertuples():
        played = str(r.played) == "True"
        if played:   # out-of-fold fit without this match
            tr = mid != mi[r.match]
            mu0, _ = R.prior_mean(Ao[tr], y[tr], prior, teams)
            th_, _ = R.fit(Ao[tr], Ad[tr], y[tr], mu0, lo, 10 if use_d else 1.0, use_d)
            if not use_d:
                th_ = np.r_[th_, np.zeros(nt)]
        else:
            th_ = np.r_[full_th, np.zeros(nt)] if not use_d else full_th
        pr, pb = pred(r, th_)
        pw = 0.5 * (1 + erf((pr - pb) / sd_diff / sqrt(2)))
        win = "Red" if pr >= pb else "Blue"
        wp = pw if win == "Red" else 1 - pw
        actual = ("Red" if r.red_score > r.blue_score else "Blue" if r.blue_score > r.red_score else "Tie") if played else ""
        red = [int(r.red1), int(r.red2)]; blue = [int(r.blue1), int(r.blue2)]
        rd, bd = sum(d[t] for t in red), sum(d[t] for t in blue)
        fmt = lambda ts: " + ".join(f"{t} {names.get(t, '')}".strip() for t in ts)
        rows.append({"Match": r.match, "Status": "played" if played else "upcoming", "Red teams": fmt(red), "Blue teams": fmt(blue),
                     "Red pred": round(pr), "Blue pred": round(pb),
                     "Red actual": r.red_score if played else None, "Blue actual": r.blue_score if played else None,
                     "Pred winner": win, "Win prob": round(wp, 2), "Actual winner": actual,
                     "Called right": (win == actual) if played else None,
                     "Red OPR sum": round(sum(o[t] for t in red), 1), "Blue DPR (pts)": round(bd, 1),
                     "Blue OPR sum": round(sum(o[t] for t in blue), 1), "Red DPR (pts)": round(rd, 1),
                     "Red defence": label(rd, th["Alliance DPR (pts)"]), "Blue defence": label(bd, th["Alliance DPR (pts)"]),
                     "Ours": OUR in red + blue})
    df = pd.DataFrame(rows, columns=COLS)
    tab["def_label"] = [label(v, th["DPR (pts)"]) for v in tab.dpr]
    return df, tab, info


TEAM_COLS = [("Team", "team"), ("Team name", "name"), ("OPR", "opr"), ("OPR rank", "opr_rank"), ("DPR (pts)", "dpr"),
             ("DPR rank", "dpr_rank"), ("Defence", "def_label"), ("Classic DPR (pts allowed)", "dpr_allowed"),
             ("Defence-adjusted (pts allowed vs expected)", "dpr_adj"), ("Video defence (s/match)", "video_def_s"), ("Matches", "played")]


def write_tabs(xlsx, df, tab):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    from reports import competition_sheet as CS
    xlsx = Path(xlsx)
    wb = load_workbook(xlsx) if xlsx.exists() else Workbook()
    th = _th()
    for name in ("Rundown", "OPR-DPR"):
        if name in wb.sheetnames:
            del wb[name]
    ws = wb.create_sheet("Rundown")
    ws.append(COLS)
    blue = PatternFill("solid", fgColor="BDD7EE", bgColor="BDD7EE")
    for r in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and np.isnan(v)) else (bool(v) if isinstance(v, (np.bool_,)) else v) for v in r])
        if r[-1]:
            for c in ws[ws.max_row][:4]:
                c.fill = blue
                c.font = Font(bold=True)
    ws2 = wb.create_sheet("OPR-DPR")
    ws2.append([h for h, _ in TEAM_COLS])
    for r in tab.sort_values("opr", ascending=False).itertuples(index=False):
        ws2.append([None if (isinstance(getattr(r, k), float) and np.isnan(getattr(r, k))) else getattr(r, k) for _, k in TEAM_COLS])
    for w in (ws, ws2):
        for c in w[1]:
            c.font = Font(bold=True)
        w.freeze_panes = "B2"
        for j, c in enumerate(w[1], 1):
            w.column_dimensions[get_column_letter(j)].width = 40 if "teams" in str(c.value) else 14
        CS._colour(w, th)
    from openpyxl.formatting.rule import FormulaRule
    for w, col in ((ws, "Q"), (ws, "R"), (ws2, "G")):
        rng = f"{col}2:{col}{w.max_row}"
        L = col
        w.conditional_formatting.add(rng, FormulaRule(formula=[f'{L}2="strong defence"'], fill=CS.GREEN))
        w.conditional_formatting.add(rng, FormulaRule(formula=[f'{L}2="weak defence"'], fill=CS.RED))
    ws.conditional_formatting.add("L2:L%d" % ws.max_row, FormulaRule(formula=['L2=TRUE'], fill=CS.GREEN))
    ws.conditional_formatting.add("L2:L%d" % ws.max_row, FormulaRule(formula=['L2=FALSE'], fill=CS.RED))
    if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 2:
        del wb["Sheet"]
    wb.save(xlsx)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xlsx"); ap.add_argument("--scouting-dir", default=str(R.D))
    a = ap.parse_args(argv)
    df, tab, info = build(a.scouting_dir)
    out = Path(a.scouting_dir)
    df.to_csv(out / "match_rundown.csv", index=False)
    tab.to_csv(out / "team_rating.csv", index=False)
    if a.xlsx:
        write_tabs(a.xlsx, df, tab)
    p = df[df.Status == "played"]
    print(f"{len(df)} matches ({len(p)} played); out-of-fold winner called right {p['Called right'].mean():.0%}; "
          f"CV MAE {info['cv'].loc[info['best_plain'], 'mae']:.1f} (OPR+prior) vs {info['cv'].loc[info['best_def'], 'mae']:.1f} (+DPR) vs {info['cv'].loc['plain', 'mae']:.1f} (plain)")
    return df, tab


if __name__ == "__main__":
    main()
