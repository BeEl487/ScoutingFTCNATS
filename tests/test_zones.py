"""reports/zones.py: mirroring, robust hull, rendering and the Overview columns."""
import numpy as np
import pandas as pd

from reports import zones as Z


def _shots():
    rng = np.random.default_rng(0)
    rows = []
    for m, al in (("Q01", "red"), ("Q02", "blue")):
        for _ in range(15):
            x, y = rng.normal(100, 3), rng.normal(100, 3)
            rows.append(dict(match=m, team="111", alliance=al, shooter_x_in=x if al == "red" else 144 - x, shooter_y_in=y, made=True))
    rows.append(dict(match="Q01", team="111", alliance="red", shooter_x_in=5, shooter_y_in=5, made=True))   # outlier
    rows.append(dict(match="Q01", team="222", alliance="red", shooter_x_in=50, shooter_y_in=50, made=True))  # too few
    rows.append(dict(match="Q01", team="?", alliance="red", shooter_x_in=50, shooter_y_in=50, made=True))
    return pd.DataFrame(rows)


def test_zone_mirrors_and_trims():
    zs = Z.team_zones(_shots())
    assert set(zs) == {"111", "222"}
    z = zs["111"]["zone"]
    assert abs(z["cx"] - 100) < 4 and abs(z["cy"] - 100) < 4      # blue mirrored onto red side
    assert z["n"] < z["n_all"] and z["area"] < 400                  # outlier trimmed
    assert abs(z["centroid_dist"] - np.hypot(32, 32)) < 6
    assert zs["222"]["zone"] is None


def test_render_and_sheet(tmp_path, monkeypatch):
    zs = Z.build(_shots(), tmp_path / "zones")
    assert (tmp_path / "zones" / "111.png").stat().st_size > 1000
    from openpyxl import load_workbook
    from reports import competition_sheet as C
    sd = tmp_path / "sd"; sd.mkdir()
    _shots().to_csv(sd / "all_shots.csv", index=False)
    pd.DataFrame([dict(match="Q01", team=111, alliance="red", shots=17, makes=17, misses=0, auto_shots=1, dist_auto_in=1, dist_teleop_in=1)]).to_csv(sd / "all_robot_summary.csv", index=False)
    monkeypatch.chdir(tmp_path)
    p = C.update_workbook(tmp_path / "t.xlsx", str(sd))
    ws = load_workbook(p)["Overview"]
    h = [c.value for c in ws[1]]
    row = {k: ws.cell(2, i + 1).value for i, k in enumerate(h)}
    assert row["Zone area"] > 0 and row["Zone max distance"] > row["Zone centroid distance"] > 0
    assert row["Zone image"] == "zone.png"


def test_quality_filter_reasons():
    s = _shots().iloc[:30].copy()
    s["clip_t"] = np.arange(len(s), dtype=float); s["confidence"] = 1.0; s["outcome"] = "made"
    s.loc[s.index[0], "confidence"] = 0.2                       # low confidence
    s.loc[s.index[1], "shooter_x_in"] = 143.5                   # off field (blue mirrored? red here -> x too large)
    s.loc[s.index[2], "match"] = "Q03"                          # graded C below
    q = pd.DataFrame([dict(match="Q01", team="111", grade="A"), dict(match="Q02", team="111", grade="A"), dict(match="Q03", team="111", grade="C")])
    tr = pd.DataFrame(dict(match="Q01", team="111", clip_t=np.arange(30, dtype=float), state="seen", speed_in_s=1.0))
    tr.loc[3, "state"] = "estimated"; tr.loc[4, "speed_in_s"] = 400.0; tr.loc[5, "speed_in_s"] = 60.0
    a = Z.annotate(s, Z.load_cfg(), q, tr)
    r = a.drop_reason
    assert r.iloc[0] == "low_confidence" and r.iloc[1] == "off_field" and r.iloc[2] == "bad_match_grade"
    assert r.iloc[3] == "estimated_position" and r.iloc[4] == "tracking_jump"
    assert r.iloc[5] == "" and bool(a.moving.iloc[5])         # moving is flagged, not dropped by default
    zs = Z.team_zones(s, Z.load_cfg(), q, tr)
    f = zs["111"]["filter"]
    assert f["total"] == 30 and f["kept"] == 25 and f["low_confidence"] == 1
