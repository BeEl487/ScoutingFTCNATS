import numpy as np
import pandas as pd
import yaml

from events.events import detect_events
from metrics.metrics import compute_metrics
from metrics.positions import build_positions
from pipeline.analyze import analyze
from track.identity import resolve_identity

FPS = 30.0
CFG = yaml.safe_load(open("configs/biobuzz.yaml"))
META = {"teams": {"red": [16091, 23567], "blue": [8565, 19237]}}
H = [4, 0, 100, 0, -4, 1000, 0, 0, 1]
N = 200


def make_tables(shot_ends_at_goal=True, overlay=True):
    frames = pd.DataFrame(dict(frame=range(N), t=np.arange(N) / FPS, vod_t=0.0, is_wide=True,
                               cam_inliers=50, H_f2i=[H] * N))
    rd = pd.DataFrame(dict(frame=range(N), det_id=range(N), alliance="red", conf=0.9,
                           x1=470, y1=520, x2=530, y2=600, gx=500, gy=600, fx=100.0, fy=100.0,
                           tracklet=0, kf_fx=100.0, kf_fy=100.0, kf_vx=0.0, kf_vy=0.0))
    rows = []
    d = 0
    for f in range(0, 18):                       # ball rolls into robot -> intake
        rows.append(dict(frame=f, det_id=d, conf=.8, cx=400 + 6 * f, cy=560, track=0))
        d += 1
    for k, f in enumerate(range(90, 102 if shot_ends_at_goal else 96)):   # launched toward red goal
        cx, cy = 500 + 10.4 * k, 540 - 17.2 * k
        rows.append(dict(frame=f, det_id=d, conf=.8, cx=cx, cy=cy, track=1))
        d += 1
    bd = pd.DataFrame(rows)
    bd["x1"], bd["y1"], bd["x2"], bd["y2"] = bd.cx - 5, bd.cy - 5, bd.cx + 5, bd.cy + 5
    for c in ("kf_cx", "kf_cy"):
        bd[c] = bd["cx" if c == "kf_cx" else "cy"]
    # an extra frame so the intake isn't at the end of data (ball track 1 extends the range)
    t = dict(frames=frames, robot_dets=rd, ball_dets=bd,
             tracklets=pd.DataFrame(dict(tracklet=[0], alliance=["red"], start_frame=[0], end_frame=[N - 1],
                                         n_dets=[N])),
             ocr=pd.DataFrame([dict(frame=5, kind="plate", det_id=5, tracklet=0, text="16091", conf=.9)]))
    if overlay:
        of = np.arange(0, N, 15)
        t["overlay"] = pd.DataFrame(dict(frame=of, t=of / FPS, clock_s=150.0,
                                         red_score=[0 if f < 110 else 1 for f in of], blue_score=0.0))
    return t


def run(t):
    ident = resolve_identity(t, META, fps=FPS)
    pos = build_positions(t, ident, FPS)
    ev = detect_events(t, ident, pos, CFG, FPS)
    return ident, pos, ev


def test_clean_sequence():
    t = make_tables()
    ident, pos, ev = run(t)
    assert list(ev.type) == ["intake", "shot", "make", "volley"] or set(ev.type) == {"intake", "shot", "make", "volley"}
    shot = ev[ev.type == "shot"].iloc[0]
    assert shot.team == 16091 and shot.frame == 90
    assert abs(shot.value - 3.0) < 0.1                       # stationary since frame 0
    mk = ev[ev.type == "make"].iloc[0]
    assert mk.related_event == shot.event_id and mk.value == 1.0
    assert ev[ev.type == "intake"].iloc[0].frame == 17
    m = compute_metrics(pos, ev, CFG, FPS, frames=t["frames"])
    r = m.iloc[0]
    assert r.team == 16091 and r.intakes == 1 and r.shots == 1 and r.makes == 1 and r.est_points == 1
    assert r.coverage_frac == 1.0 and abs(r.intake_to_shot_med_s - (90 - 17) / FPS) < 1e-6


def test_shot_without_overlay():
    ident, pos, ev = run(make_tables(overlay=False))
    mk = ev[ev.type == "make"]
    assert len(mk) == 1 and mk.conf.iloc[0] < 0.6            # ball-track only, low confidence
    _, _, ev2 = run(make_tables(shot_ends_at_goal=False, overlay=False))
    assert len(ev2[ev2.type == "miss"]) == 1 and len(ev2[ev2.type == "make"]) == 0


def test_miss_with_overlay_no_score():
    t = make_tables(shot_ends_at_goal=False)
    t["overlay"]["red_score"] = 0.0
    _, _, ev = run(t)
    assert len(ev[ev.type == "miss"]) == 1


def test_intake_cancelled():
    t = make_tables()
    bd = t["ball_dets"]
    extra = pd.DataFrame([dict(frame=f, det_id=1000 + f, conf=.7, cx=505 + 0.5 * (f - 25), cy=560, track=5,
                               x1=0, y1=0, x2=0, y2=0, kf_cx=0, kf_cy=0) for f in range(25, 32)])
    t["ball_dets"] = pd.concat([bd, extra], ignore_index=True)
    _, _, ev = run(t)
    assert ev[ev.frame == 17].type.iloc[0] == "intake_cancelled"


def test_empty_tables_no_crash(tmp_path):
    res = analyze(tmp_path, CFG, META)
    assert len(res["events"]) == 0
    assert sorted(res["metrics"].team) == [8565, 16091, 19237, 23567]
    assert (tmp_path / "metrics.parquet").exists() and (tmp_path / "events.csv").exists()


def test_analyze_end_to_end(tmp_path):
    t = make_tables()
    for k, v in t.items():
        v.to_parquet(tmp_path / f"{k}.parquet")
    res = analyze(tmp_path, CFG, META)
    assert (res["events"].type == "make").sum() == 1
    assert res["robot_positions"].held.max() == 1
    assert pd.read_parquet(tmp_path / "identity.parquet").team.iloc[0] == 16091
