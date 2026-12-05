import numpy as np

from track.tracker import BallTracker, RobotTracker


def test_crossing_robots_no_swap():
    fps = 30
    rt = RobotTracker(fps)
    truth = {}
    assign = {}
    did = 0
    for f in range(120):
        a = (20 + f * 1.0, 60.0)
        b = (140 - f * 1.0, 64.0)
        dets = []
        for name, p in (("A", a), ("B", b)):
            dets.append(dict(det_id=did, alliance="red", fx=p[0], fy=p[1], conf=0.9))
            truth[did] = name
            did += 1
        assign.update(rt.update(f, dets))
    rows = rt.finalize()
    by = {}
    for d, r in assign.items():
        by.setdefault(r["tracklet"], set()).add(truth[d])
    assert all(len(v) == 1 for v in by.values())      # no tracklet mixes robots
    assert len(rows) >= 4                              # split at crossing
    assert any(r["split_from"] for r in rows)


def test_alliance_gating_and_gap():
    rt = RobotTracker(30)
    r1 = rt.update(0, [dict(det_id=0, alliance="red", fx=50, fy=50, conf=1)])
    r2 = rt.update(1, [dict(det_id=1, alliance="blue", fx=51, fy=50, conf=1)])
    assert r1[0]["tracklet"] != r2[1]["tracklet"]
    for f in range(2, 10):
        rt.update(f, [])
    r3 = rt.update(10, [dict(det_id=2, alliance="red", fx=55, fy=50, conf=1)])
    assert r3[2]["tracklet"] == r1[0]["tracklet"]      # gap tolerance
    rt.update(100, [])
    r4 = rt.update(101, [dict(det_id=3, alliance="red", fx=55, fy=50, conf=1)])
    assert r4[3]["tracklet"] != r1[0]["tracklet"]


def test_ball_tracker():
    bt = BallTracker(30)
    ids = set()
    for f in range(10):
        ids.add(bt.update(f, [dict(det_id=f, cx=100 + 10 * f, cy=200, conf=.5)])[f]["track"])
    assert len(ids) == 1
    tr = bt.finalize()
    assert tr[0]["n_dets"] == 10
