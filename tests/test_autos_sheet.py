"""Synthetic test for reports/autos_sheet.py: fake auto paths, clustering, PNGs, Autos tab, notes preserved."""
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

from reports import autos_sheet as A


def _path(kind, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 300)               # 10 s at 30 fps
    if kind == "line":                        # near-left straight up to far-left
        x, y = 20 + 0 * t, 10 + 110 * t
    elif kind == "L":                         # near-left -> centre -> far-right
        x = np.where(t < .5, 20 + 104 * t, 72 + 104 * (t - .5))
        y = np.where(t < .5, 10 + 124 * t, 72 + 0 * t)
    else:                                     # right-side arc
        x, y = 120 - 40 * np.sin(np.pi * t), 15 + 100 * t
    x, y = x + rng.normal(0, 1, t.size), y + rng.normal(0, 1, t.size)
    y[150] += 60                              # single-frame jump outlier
    return t * 10, x, y


def _make_data(d):
    tr, sh = [], []
    plan = {11143: ["line", "line", "L"], 23334: ["arc", "arc", "arc"], 30405: ["L", "line", "arc"]}
    for team, kinds in plan.items():
        for mi, kind in enumerate(kinds):
            m = f"Q{mi * 3 + 2:02d}"
            t, x, y = _path(kind, team + mi)
            for f in range(t.size):
                tr.append(dict(match=m, team=team, alliance="red", frame=f, clip_t=t[f], match_t=t[f],
                               period="auto", field_x_in=x[f], field_y_in=y[f], speed_in_s=0, state="seen"))
            tr.append(dict(match=m, team=team, alliance="red", frame=999, clip_t=40, match_t=40, period="teleop",
                           field_x_in=70, field_y_in=70, speed_in_s=0, state="seen"))
            sh += [dict(match=m, team=team, alliance="red", clip_t=5, match_t=5, period="auto",
                        shooter_x_in=x[100], shooter_y_in=y[100], still_s=1, made=True),
                   dict(match=m, team=team, alliance="red", clip_t=6, match_t=6, period="auto",
                        shooter_x_in=x[200], shooter_y_in=y[200], still_s=1, made=False)]
    # team with only 2 s of auto -> skipped
    for f in range(60):
        tr.append(dict(match="Q02", team=99999, alliance="blue", frame=f, clip_t=f / 30, match_t=f / 30,
                       period="auto", field_x_in=50, field_y_in=50, speed_in_s=0, state="seen"))
    pd.DataFrame(tr).to_csv(d / "all_robot_track.csv", index=False)
    pd.DataFrame(sh).to_csv(d / "all_shots.csv", index=False)


def test_autos_sheet(tmp_path):
    _make_data(tmp_path)
    xp = tmp_path / "scouting.xlsx"
    wb = Workbook()
    wb.active.title = "Competition"
    wb.active.append(["Team", "Notes"])
    wb.active.append([11143, "keep me"])
    wb.save(xp)

    A.update_autos(xp, tmp_path)
    ws = load_workbook(xp)["Autos"]
    ws["J2"] = "fast auto"                    # user note for first team row (11143)
    ws.parent.save(xp)
    A.update_autos(xp, tmp_path)              # second run must keep the note

    wb = load_workbook(xp)
    assert wb.sheetnames[0] == "Competition" and wb["Competition"]["B2"].value == "keep me"
    ws = wb["Autos"]
    hdr = [c.value for c in ws[1]]
    assert hdr[0] == "Team" and hdr[-1] == "Notes" and hdr[1] == "Auto 1 image"
    teams = [ws.cell(r, 1).value for r in range(2, ws.max_row + 1)]
    assert teams == [11143, 23334, 30405, 99999]
    assert ws["J2"].value == "fast auto"
    anchors = sorted((i.anchor._from.row, i.anchor._from.col) for i in ws._images)
    # 11143: 2 clusters, 23334: 1, 30405: 3, 99999: none (too short)
    assert anchors == [(1, 1), (1, 3), (2, 1), (3, 1), (3, 3), (3, 5)]
    assert "3/3" in ws["C3"].value and "6 shots (3 made)" in ws["C3"].value
    assert "2/3" in ws["C2"].value and "Q02" in ws["C2"].value
    assert "No auto" in ws["C5"].value
    assert (tmp_path / "autos" / "30405_auto3.png").exists()
    assert not (tmp_path / "autos" / "23334_auto2.png").exists()


def test_distance_direction_matters():
    a = np.c_[np.linspace(0, 100, 30), np.zeros(30)]
    assert A.path_distance(a, a) < 1e-6
    assert A.path_distance(a, a[::-1]) > 100
