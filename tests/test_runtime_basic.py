import math
import subprocess

import numpy as np
import pytest

from common.config import deep_merge
from common.geometry import field_polygon_in_image, homography, local_ppi, project
from common.store import MatchStore, load_match
from ingest.overlay import parse_clock, parse_score
from ingest.video import VideoReader, probe

FP = [[0, 0], [144, 0], [144, 144], [0, 144]]
IP = [[260, 1030], [1660, 1030], [1370, 300], [550, 300]]


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}, "d": 4}) == {"a": {"b": 3, "c": 2}, "d": 4}


def test_geometry_roundtrip():
    H = homography(FP, IP)
    img = project(H, FP)
    assert np.allclose(img, IP, atol=1e-3)
    pts = np.array([[10.0, 20.0], [100.0, 90.0]])
    back = project(np.linalg.inv(H), project(H, pts))
    assert np.allclose(back, pts, atol=1e-6)
    assert local_ppi(H, 72, 72) > 0
    assert field_polygon_in_image(H).shape == (4, 2)


def test_overlay_parsing():
    assert parse_clock("2:30") == 150.0
    assert parse_clock("0:07") == 7.0
    assert parse_clock("1;05") == 65.0
    assert parse_clock("230") == 150.0
    assert math.isnan(parse_clock("abc"))
    assert math.isnan(parse_clock("1:99"))
    assert parse_score("45") == 45.0
    assert parse_score("O5") == 5.0
    assert math.isnan(parse_score(""))


def test_store_roundtrip(tmp_path):
    s = MatchStore(tmp_path)
    s.add("a", dict(frame=0, x=1.5, h=None))
    s.add_many("a", [dict(frame=1, x=2.5, h=None)])
    s.add("b", dict(frame=0, H=[1.0] * 9))
    s.save_npy("e", np.ones((2, 3), np.float16))
    s.flush()
    t = load_match(tmp_path)
    assert list(t["a"].frame) == [0, 1] and len(t["b"].H[0]) == 9
    assert np.load(tmp_path / "e.npy").shape == (2, 3)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "t.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=320x240:rate=30:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)],
                   check=True)
    return p


@pytest.mark.parametrize("gpu", [True, False])
def test_video_reader(clip, gpu):
    info = probe(clip)
    assert info["width"] == 320 and abs(info["fps"] - 30) < 0.01
    frames = list(VideoReader(clip, gpu=gpu))
    assert len(frames) == 30
    i, t, img = frames[5]
    assert i == 5 and abs(t - 5 / 30) < 1e-6 and img.shape == (240, 320, 3)
