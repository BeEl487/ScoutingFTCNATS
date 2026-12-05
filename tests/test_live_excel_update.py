from datetime import datetime

import pandas as pd

from reports import competition_sheet as CS
from reports import live_excel_update as L


def test_match_key_order():
    assert sorted(["Q10", "Q2", "SF1", "Q9"], key=L.match_key) == ["Q2", "Q9", "Q10", "SF1"]


def test_summary_text():
    t = datetime(2026, 12, 6, 10, 17)
    assert L.summary_text(["Q38", "Q39"], ["Q38", "Q39"], t) == "Excel updated through Q39, new shots from Q38-Q39 (06 Dec 10:17)."
    assert "from Q39 (" in L.summary_text(["Q39"], ["Q39"], t)
    assert "NOT updated" in L.summary_text(["Q39"], [], t, "locked")


def test_top_teams_rows():
    rk = pd.DataFrame({"rank": [2, 1, 3], "team": [22, 11, 33], "avg_rp": [5.0, 6.0, 4.0]})
    ov = [{"team": 11, "acc": 0.7, "avg_shots": 10, "avg_makes": 7, "matches": 2}]
    rat = pd.DataFrame({"team": [11], "opr": [90.0], "dpr": [3.0]})
    rows = CS.top_teams_rows(rk, ov, rat, None, {"11": "A"}, n=2)
    assert [r["team"] for r in rows] == [11, 22]
    assert rows[0]["opr"] == 90.0 and rows[0]["acc"] == 0.7 and rows[0]["name"] == "A"
    assert rows[1]["acc"] is None and rows[1]["matches"] == 0
