import subprocess
import sys
import types

import numpy as np
import pytest

from common.store import load_match


class StubRobotTracker:
    def __init__(self, fps, **kw):
        self.n = 0

    def update(self, frame, dets):
        return {d["det_id"]: dict(tracklet=0, kf_fx=d["fx"], kf_fy=d["fy"], kf_vx=0.0, kf_vy=0.0) for d in dets}

    def finalize(self):
        return [dict(tracklet=0, alliance="red", start_frame=0, end_frame=1, n_dets=1, split_from=[])]


class StubBallTracker:
    def __init__(self, fps, **kw):
        pass

    def update(self, frame, dets):
        return {d["det_id"]: dict(track=0, kf_cx=d["cx"], kf_cy=d["cy"], kf_vx=0.0, kf_vy=0.0) for d in dets}

    def finalize(self):
        return []


class FakeDetector:
    precision = "fake"

    def __init__(self, *a, **k):
        pass

    def __call__(self, frames):
        return [dict(xyxy=np.array([[100, 100, 200, 220], [300, 300, 320, 320]], np.float32),
                     conf=np.array([0.9, 0.8], np.float32), cls=np.array([0, 2])) for _ in frames]


def test_run_match_smoke(tmp_path, monkeypatch):
    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=640x360:rate=30:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(clip)], check=True)
    import detect.detector as dd
    monkeypatch.setattr(dd, "Detector", FakeDetector)
    from pipeline.run_match import run_match
    bc = {"calibration": {"field_points": [[0, 0], [144, 0], [144, 144], [0, 144]],
                          "image_points": [[100, 340], [540, 340], [480, 40], [160, 40]], "reference_frame": None},
          "robot_ground_frac": 0.5}
    perf = run_match(clip, tmp_path / "out", {"classes": ["robot_red", "robot_blue", "ball"]}, bc,
                     {"match_id": "T"}, "none.pt",
                     dict(ocr=False, embed=False, run_analysis=False, gpu_decode=False,
                          robot_tracker_cls=StubRobotTracker, ball_tracker_cls=StubBallTracker))
    t = load_match(tmp_path / "out")
    assert len(t["frames"]) == 30 and t["frames"].is_wide.all()
    assert len(t["robot_dets"]) == 30 and len(t["ball_dets"]) == 30
    assert t["robot_dets"].fx.notna().all()
    assert (tmp_path / "out" / "perf.json").exists() and perf["frames"] == 30
