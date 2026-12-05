import json
import cv2
import numpy as np
import pandas as pd
import pytest

from review_ui.render import render_review
from review_ui.summary import write_summary
from tests import eval_synth, bench

FPS = 10


def make_fixture(d):
    n = 40
    t = np.arange(n) / FPS
    wide = np.ones(n, bool); wide[20:28] = False
    pd.DataFrame({"frame": range(n), "t": t, "vod_t": t, "is_wide": wide}).to_parquet(d / "frames.parquet")
    rows, pos = [], []
    for f in range(n):
        for k, (al, tm) in enumerate([("red", 111), ("blue", 222)]):
            x = 20 + f * 2 + 40 * k
            rows.append(dict(frame=f, det_id=f * 2 + k, alliance=al, conf=.9, x1=100 + k * 300 + f, y1=100, x2=160 + k * 300 + f,
                             y2=200, fx=x, fy=50.0 + 40 * k, tracklet=k))
            if wide[f]:
                pos.append(dict(frame=f, t=f / FPS, team=tm, alliance=al, fx=x, fy=50.0 + 40 * k, observed=True,
                                id_conf=.9, held=1))
    pd.DataFrame(rows).to_parquet(d / "robot_dets.parquet")
    pd.DataFrame(pos).to_parquet(d / "robot_positions.parquet")
    pd.DataFrame({"frame": range(n), "det_id": range(n), "conf": .5, "x1": 50, "y1": 50, "x2": 60, "y2": 60,
                  "fx": 30.0, "fy": 30.0, "track": 0}).to_parquet(d / "ball_dets.parquet")
    pd.DataFrame({"tracklet": [0, 1], "alliance": ["red", "blue"], "team": [111, 222], "conf": [.9, .3],
                  "method": ["ocr", "appearance"], "dropped": False, "ocr_votes": 3, "app_margin": .2}).to_parquet(d / "identity.parquet")
    pd.DataFrame({"tracklet": [0, 1], "alliance": ["red", "blue"], "start_frame": 0, "end_frame": n - 1,
                  "n_dets": n}).to_parquet(d / "tracklets.parquet")
    pd.DataFrame({"event_id": [0, 1], "frame": [5, 15], "t": [.5, 1.5], "type": ["intake", "shot"], "team": [111, 222],
                  "alliance": ["red", "blue"], "ball_track": 0, "fx": 30.0, "fy": 30.0, "value": 1.0,
                  "conf": [.9, .2], "related_event": -1}).to_parquet(d / "events.parquet")
    pd.DataFrame({"team": [111, 222], "alliance": ["red", "blue"], "intakes": [1, 0], "shots": [0, 1]}).to_parquet(d / "metrics.parquet")
    (d / "perf.json").write_text(json.dumps({"fps": 55.2, "precision": "fp16", "gpu_util": [10, 50]}))
    w = cv2.VideoWriter(str(d / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    for f in range(n):
        w.write(np.full((360, 640, 3), 80, np.uint8))
    w.release()


@pytest.fixture
def fx(tmp_path):
    make_fixture(tmp_path)
    return tmp_path


def test_summary(fx):
    p = write_summary(fx)
    s = p.read_text()
    assert "Per-team metrics" in s and "non-wide gap" in s and "low confidence" in s
    assert "fps: 55.2" in s and "robot_dets" in s


def test_render(fx):
    game = {"goals": {"red": {"x": 132, "y": 132}, "blue": {"x": 12, "y": 132}}}
    p = render_review(fx / "clip.mp4", fx, game, {})
    assert p.exists() and p.stat().st_size > 1000
    for n in ("field_heatmaps.png", "timeline.png", "identity.png"):
        assert (fx / "review" / n).exists()
    cap = cv2.VideoCapture(str(p))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) >= 38
    ok, fr = cap.read()
    assert ok and fr.shape[0] == 720


def test_eval(fx, tmp_path):
    gt = tmp_path / "gt"; gt.mkdir()
    json.dump({"fps": FPS, "cut_intervals": [[20, 27]]}, open(gt / "gt_meta.json", "w"))
    r = [dict(frame=f, team=tm, alliance=al, x=20 + f * 2 + 40 * k, y=50.0 + 40 * k, plate_visible=bool(f % 2))
         for f in range(40) for k, (al, tm) in enumerate([("red", 111), ("blue", 222)])]
    pd.DataFrame(r).to_csv(gt / "gt_robots.csv", index=False)
    pd.DataFrame([dict(frame=f, ball_id=0, x=30, y=30, h=0, px=55, py=55, state="ground") for f in range(40)]).to_csv(gt / "gt_balls.csv", index=False)
    pd.DataFrame([dict(frame=5, t=.5, type="intake", team=111, ball_id=0),
                  dict(frame=16, t=1.6, type="shot", team=222, ball_id=0),
                  dict(frame=30, t=3.0, type="make", team=222, ball_id=0)]).to_csv(gt / "gt_events.csv", index=False)
    R = eval_synth.evaluate(fx, gt)
    assert R["robots"]["identity_acc"] == pytest.approx(1.0)
    assert R["robots"]["per_team"][111]["mean_err_in"] == pytest.approx(0, abs=1e-6)
    assert R["balls"]["recall"] == pytest.approx(1.0)
    assert R["events"]["intake"]["recall"] == 1 and R["events"]["shot"]["recall"] == 1
    assert R["events"]["make"]["recall"] == 0
    assert R["coverage"]["cut_flagged_nonwide"] == 1.0
    assert (fx / "eval.md").exists() and (fx / "eval.json").exists()


def test_bench_agreement():
    a = [dict(xyxy=np.array([[0, 0, 10, 10.]]), conf=np.array([.9]), cls=np.array([2]))]
    b = [dict(xyxy=np.array([[1, 0, 11, 10.]]), conf=np.array([.9]), cls=np.array([2]))]
    g = bench.agreement(a, b)
    assert g["recall"] == 1 and g["max_pos_diff_px"] == pytest.approx(1.0)
    assert bench.agreement(a, [dict(xyxy=np.zeros((0, 4)), conf=np.zeros(0), cls=np.zeros(0))])["recall"] == 0


def test_cli_parser():
    from pipeline.cli import build_parser
    a = build_parser().parse_args(["train", "--epochs", "3"])
    assert a.epochs == 3 and a.batch == "auto"
