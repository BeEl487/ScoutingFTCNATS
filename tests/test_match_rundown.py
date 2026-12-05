import tempfile
from pathlib import Path

from reports import match_rundown as M


def test_rundown_builds_and_writes_tabs():
    df, tab, info = M.build()
    assert len(df) == 63 and df.Ours.sum() >= 6
    assert set(df["Pred winner"]) <= {"Red", "Blue"} and df["Win prob"].between(0.5, 1).all()
    assert tab.team.is_unique and set(tab.def_label) <= {"strong defence", "weak defence", "average"}
    with tempfile.TemporaryDirectory() as d:
        x = Path(d) / "t.xlsx"
        M.write_tabs(x, df, tab)
        from openpyxl import load_workbook
        wb = load_workbook(x)
        assert "Rundown" in wb.sheetnames and "OPR-DPR" in wb.sheetnames
        assert wb["Rundown"].max_row == 64
