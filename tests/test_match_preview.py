"""reports/match_preview: schedule inference, roles, Upcoming tab."""
import shutil
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from reports import match_preview as MP


def test_preview_fake_schedule(tmp_path):
    sd = tmp_path / "sc"
    shutil.copytree("data/scouting", sd, ignore=shutil.ignore_patterns("backups", "screenshots", "*.xlsx", "previews"))
    (sd / "our_schedule.csv").unlink(missing_ok=True)
    sched, played, note = MP.load_schedule(sd)
    assert list(sched.columns) == MP.SCHED_COLS and len(sched) >= 1 and "template" in note
    res = MP.build_previews(tmp_path / "t.xlsx", str(sd), only_upcoming=False, render=False)
    roles = {r["role"] for r in res["rows"]}
    assert {"us", "partner", "opponent"} <= roles
    wb = load_workbook(res["xlsx"])
    assert MP.TAB in wb.sheetnames and wb[MP.TAB].max_row > 1
    assert (sd / "previews" / f"{sched.match.iat[0]}.md").exists()
