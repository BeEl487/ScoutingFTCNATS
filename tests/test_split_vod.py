"""Unit tests for ingest/split_vod.py (pure logic only: no video, GPU or network)."""
import math

import numpy as np
import pytest

from ingest.split_vod import (CLOCK_BOX, LABEL_BOX, MATCH_LEN_S, PAD_AFTER_S, PAD_BEFORE_S,
                              _is_clock_box, clip_window, cluster_matches, flag_segment,
                              parse_clock_text, parse_match_label)


# ---- clock text ------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("2:30", 150), ("0:00", 0), ("1:54", 114), ("230", 150), ("0:05", 5), ("1:59", 119),
])
def test_parse_clock_ok(text, expected):
    assert parse_clock_text(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "9:99", "3:00", "2:75", "7", "02", "33", "12345", None])
def test_parse_clock_rejects(text):
    assert math.isnan(parse_clock_text(text))


# ---- match label -----------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("Qualification 3 of 63", "Q03"), ("Qualification 26 of 63", "Q26"),
    ("qualification 12 of 63", "Q12"), ("Qualification 1 of 63", "Q01"),
    ("Semifinal 2-1", "SF2-1"), ("Semifinal 1 Match 2", "SF1-2"), ("Final 1", "F1"),
])
def test_parse_label(text, expected):
    assert parse_match_label(text) == expected


def test_parse_label_none():
    assert parse_match_label("Australia Championship") is None
    assert parse_match_label("") is None


# ---- clustering ------------------------------------------------------------------
def _match_readings(end_s, skip=(), auto=True, transition=8.0):
    """Clock readings, 1/s: auto 2:30->2:00, transition 0:08->0:00, teleop 2:00->0:00 (ends end_s)."""
    out = [(end_s - 120 + k, 120 - k) for k in range(121)]
    if auto:
        e_a = end_s - transition                       # t + clock during auto
        out += [(e_a - 150 + k, 150 - k) for k in range(31)]
        out += [(end_s - 120 - 8 + k, 8 - k) for k in range(9)]
    return [(t, c) for t, c in out if not any(a <= t <= b for a, b in skip)]


def test_single_match_boundaries():
    segs = cluster_matches(_match_readings(1000.0))
    assert len(segs) == 1
    assert segs[0]["start_s"] == pytest.approx(1000.0 - 158.0, abs=1)   # 30 + 8 + 120
    assert segs[0]["end_s"] == pytest.approx(1000.0, abs=1)
    assert segs[0]["auto_seen"]
    conf, notes = flag_segment(segs[0])
    assert conf == 1.0 and notes == ""


def test_two_matches_separated():
    segs = cluster_matches(_match_readings(500.0) + _match_readings(1000.0))
    assert [round(s["end_s"]) for s in segs] == [500, 1000]


def test_static_idle_clocks_make_no_match():
    # pre-match static 2:30 for 60 s and post-match static 0:00 for 60 s
    rd = [(100.0 + i, 150.0) for i in range(60)] + [(400.0 + i, 0.0) for i in range(60)]
    assert cluster_matches(rd) == []


def test_replay_and_noise_do_not_make_matches():
    rd = _match_readings(600.0)
    rd += [(700.0 + i, 20.0 - i % 3) for i in range(5)]
    rd += [(800.0, 95.0), (803.0, 12.0), (950.0, 140.0)]     # stray OCR misreads
    segs = cluster_matches(rd)
    assert len(segs) == 1 and round(segs[0]["end_s"]) == 600


def test_clock_hidden_for_cutaway_still_one_match():
    segs = cluster_matches(_match_readings(2000.0, skip=[(1900.0, 1925.0)]))
    assert len(segs) == 1
    assert segs[0]["end_s"] == pytest.approx(2000.0, abs=1)


def test_unusual_transition_is_reported():
    segs = cluster_matches(_match_readings(3000.0, transition=15.0))
    assert len(segs) == 1
    assert segs[0]["transition_s"] == pytest.approx(15.0, abs=1.5)
    assert segs[0]["start_s"] == pytest.approx(3000.0 - 165.0, abs=1.5)
    assert "unusual" in flag_segment(segs[0])[1]


def test_missing_auto_extrapolates_start():
    segs = cluster_matches(_match_readings(1000.0, auto=False))
    assert len(segs) == 1 and segs[0]["start_s"] == pytest.approx(1000.0 - 158.0, abs=1)
    conf, notes = flag_segment(segs[0])
    assert conf < 1.0 and "auto" in notes


def test_partial_teleop_is_flagged():
    segs = cluster_matches(_match_readings(1000.0, skip=[(980.0, 1000.0)]))
    assert len(segs) == 1
    assert flag_segment(segs[0])[0] < 1.0


def test_too_few_readings_dropped():
    assert cluster_matches([(10.0 + i, 100.0 - i) for i in range(5)]) == []


def test_out_of_range_clock_ignored():
    assert cluster_matches([(float(i), 999.0) for i in range(50)]) == []


# ---- clip window -----------------------------------------------------------------
def test_clip_window_padding():
    a, dur = clip_window(850.0, 1000.0)
    assert a == 850.0 - PAD_BEFORE_S
    assert dur == pytest.approx(150.0 + PAD_BEFORE_S + PAD_AFTER_S)   # window is end - start + pads


def test_clip_window_clamped_to_vod():
    a, dur = clip_window(2.0, 152.0, vod_len_s=155.0)
    assert a == 0.0 and a + dur == 155.0


# ---- overlay geometry ------------------------------------------------------------
def test_boxes_inside_1080p_and_layouts_offset():
    for boxes in (CLOCK_BOX, LABEL_BOX):
        for x, y, w, h in boxes.values():
            assert 0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080
    assert CLOCK_BOX["bottom"][1] - CLOCK_BOX["top"][1] == 825       # same graphic, shifted


def test_clock_box_detector():
    white = np.full((90, 190), 255, np.uint8)
    digits = white.copy()
    digits[20:70, 60:130] = 0                                       # black digit ink
    assert _is_clock_box(digits)
    assert not _is_clock_box(white)                                  # no ink
    assert not _is_clock_box(np.full((90, 190), 40, np.uint8))       # dark scene
    noise = np.random.default_rng(0).integers(0, 255, (90, 190)).astype(np.uint8)
    assert not _is_clock_box(noise)
