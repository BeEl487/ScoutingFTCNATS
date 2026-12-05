import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from ingest import broadcast_parser as bp

VOD = Path("videos/FIRST Tech Challenge National Championship.mp4")
needs_vod = pytest.mark.skipif(not VOD.exists() or not shutil.which("ffmpeg"), reason="VOD/ffmpeg missing")


def _frame(t, tmp_path):
    out = tmp_path / f"f{t}.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t), "-i", str(VOD), "-frames:v", "1", str(out)], check=True)
    return cv2.imread(str(out))


def test_parse_clock():
    assert bp.parse_clock("1:54") == 114
    assert bp.parse_clock("0:07") == 7
    assert bp.parse_clock("1:99") is None
    assert bp.parse_clock("") is None


def test_results_consistent():
    d = {"match": 7, "red_score": 92, "blue_score": 130, "red_teams": [1, 2], "blue_teams": [3, 4],
         "breakdown": {"leave_park": (21, 26), "hive": (70, 82), "flower": (0, 0), "garden": (1, 2), "foul": (0, 20)}}
    assert bp.results_consistent(d)
    d["red_score"] = 93
    assert not bp.results_consistent(d)


def test_classify_other_on_blank():
    assert bp.classify_frame(np.zeros((1080, 1920, 3), np.uint8)) == "other"


@needs_vod
def test_match_live_frame(tmp_path):
    img = _frame(3600, tmp_path)
    assert bp.classify_frame(img) == "match_live"
    d = bp.parse_frame(img)
    assert d["match"] == 8 and d["n_matches"] == 63
    assert d["red_teams"] == [11258, 37617] and d["blue_teams"] == [35750, 15144]
    assert (d["red_score"], d["blue_score"]) == (16, 8)
    assert d["clock_s"] == 114
    assert d["blue_icons"]["robot"] == ["check", "cross"]


@needs_vod
def test_results_frame(tmp_path):
    img = _frame(4000, tmp_path)
    assert bp.classify_frame(img) == "results"
    d = bp.parse_frame(img)
    assert d["match"] == 7 and d["valid"]
    assert d["red_teams"] == [21657, 18363] and d["blue_teams"] == [31784, 18360]
    assert (d["red_score"], d["blue_score"]) == (92, 130)
    assert d["breakdown"]["hive"] == (70, 82) and d["breakdown"]["foul"] == (0, 20)


@needs_vod
def test_scan_vod_short(tmp_path):
    out = tmp_path / "r.csv"
    rows = bp.scan_vod(VOD, step_s=5, out_csv=out, start_s=3995, end_s=4005)
    assert out.exists() and rows and rows[0]["match"] == 7 and rows[0]["valid"]
