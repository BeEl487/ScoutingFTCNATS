"""Smoke + consistency tests for the synthetic match generator (small, CPU only)."""
import json
from collections import defaultdict

import pandas as pd
import pytest
import yaml

from tests.synth import synth


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    synth.main(["--out", str(d), "--seed", "1", "--duration", "12", "--fps", "15", "--train-frames", "24"])
    return d


def test_files_exist(out):
    t = out / "test"
    for f in ("clip.mp4", "gt_robots.csv", "gt_balls.csv", "gt_events.csv", "gt_meta.json", "broadcast.yaml",
              "match_meta.json", "reference.png"):
        assert (t / f).exists() and (t / f).stat().st_size > 0, f
    bc = yaml.safe_load(open(t / "broadcast.yaml"))
    assert set(bc["overlay"]) == {"clock", "red_score", "blue_score"}
    meta = json.load(open(t / "gt_meta.json"))
    assert meta["cut_intervals"] and len(meta["H_f2i"]) == 9


def test_gt_consistency(out):
    t = out / "test"
    meta = json.load(open(t / "gt_meta.json"))
    rob = pd.read_csv(t / "gt_robots.csv")
    ev = pd.read_csv(t / "gt_events.csv")
    assert len(rob) == 4 * meta["n_frames"]
    assert (rob.held >= 0).all() and (rob.held <= 3).all()
    assert rob.x.between(0, 144).all() and rob.y.between(0, 144).all()
    assert ev.frame.is_monotonic_increasing
    # held count reconstructed from events matches ground truth
    held = defaultdict(int)
    by_frame = {f: g for f, g in ev.groupby("frame")}
    for f in range(meta["n_frames"]):
        if f in by_frame:
            for _, e in by_frame[f].iterrows():
                if e.type == "intake":
                    held[e.team] += 1
                elif e.type == "shot":
                    held[e.team] -= 1
                assert held[e.team] >= 0
        for _, r in rob[rob.frame == f].iterrows():
            assert held[r.team] == r.held
    # per-ball event ordering: intake -> shot -> make|miss
    for bid, g in ev.groupby("ball_id"):
        state = "ground"
        for ty in g.type:
            if ty == "intake":
                assert state == "ground"; state = "held"
            elif ty == "shot":
                assert state == "held"; state = "air"
            else:
                assert ty in ("make", "miss") and state == "air"; state = "ground"


def test_train_set(out):
    tr = out / "train"
    d = yaml.safe_load(open(tr / "data.yaml"))
    assert d["names"] == {0: "robot_red", 1: "robot_blue", 2: "ball"}
    ntr = len(list((tr / "images" / "train").glob("*.jpg")))
    nva = len(list((tr / "images" / "val").glob("*.jpg")))
    assert ntr > 0 and nva > 0 and ntr + nva == 24
    for lab in (tr / "labels" / "train").glob("*.txt"):
        for line in lab.read_text().split("\n"):
            if line:
                c, *v = line.split()
                assert int(c) in (0, 1, 2) and all(0 <= float(x) <= 1 for x in v)
