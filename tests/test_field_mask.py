"""Headless tests for calib/field_mask.py (fit + yaml save) and calib/field_map.py. No GUI."""
from __future__ import annotations

import numpy as np
import yaml

from calib import field_mask as fm
from calib.field_map import FieldMap, floor_mask, in_floor, load_H, to_field

# A plausible broadcast camera: field inches -> image px.
TRUE_F2I = np.array([[7.2, 2.5, 520.0], [-0.9, -3.1, 790.0], [0.0, 0.0011, 1.0]])
TRUE_I2F = np.linalg.inv(TRUE_F2I)

SAMPLE = """# header comment
calibration:
  field_points: [[0,0],[144,0],[144,144],[0,144]]
  image_points: [[560,750],[1765,630],[1415,318],[690,322]]
  reference_frame: null
overlay:
  clock: [865,950,190,90]   # inline comment
mask_band: [825, 1080]
# Hive goals [x,y,w,h]: never count as robots.
hive_boxes: [[915,95,180,190],[1095,80,180,190]]
"""


def _img(pts):
    return fm.project(TRUE_F2I, pts)


def test_fit_recovers_true_H_with_noisy_corners_and_extras():
    rng = np.random.default_rng(0)
    corners = _img(fm.CORNER_FIELD) + rng.normal(0, 8, (4, 2))  # corners badly guessed
    lm = [f for _, f in fm.landmarks()]
    extras = [[*_img([f])[0] + rng.normal(0, 0.5, 2), *f] for f in lm]
    H4 = fm.fit_H(corners)
    H = fm.fit_H(corners, extras)
    test = np.array([[10, 10], [72, 72], [130, 20], [30, 140]], float)
    err4 = np.abs(fm.project(H4, _img(test)) - test).max()
    err = np.abs(fm.project(H, _img(test)) - test).max()
    assert err < err4 / 2 and err < 1.0, (err, err4)
    rc = fm.refined_corners(H)
    assert np.abs(rc - _img(fm.CORNER_FIELD)).max() < np.abs(corners - _img(fm.CORNER_FIELD)).max()
    assert len(fm.residuals(H, corners, extras)) == 4 + len(extras)


def test_exact_four_points():
    corners = _img(fm.CORNER_FIELD)
    H = fm.fit_H(corners)
    assert np.allclose(fm.project(H, corners), fm.CORNER_FIELD, atol=1e-3)


def test_parse_landmark():
    lm = fm.landmarks()
    assert fm.parse_landmark("0") == lm[0][1] == (72.0, 0.0)
    assert fm.parse_landmark("36, 48") == (36.0, 48.0)
    assert fm.parse_landmark("999") is None and fm.parse_landmark("abc") is None


def test_outline_polygon_and_verify_image():
    H = fm.fit_H(_img(fm.CORNER_FIELD))
    poly = fm.field_outline_polygon(H, (1080, 1920))
    assert len(poly) >= 3
    assert all(-1 <= x <= 1920 and -1 <= y <= 1080 for x, y in poly)
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    v = fm.verify_image(frame, H, poly)
    assert v.shape == (720, 1280 + 720, 3)


def test_save_config_keeps_comments_and_round_trips(tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text(SAMPLE, encoding="utf-8")
    corners = _img(fm.CORNER_FIELD)
    extras = [[*_img([[72, 0]])[0], 72, 0], [*_img([[144, 72]])[0], 144, 72]]
    H = fm.fit_H(corners, extras)
    poly = [[100, 900], [1800, 800], [1500, 300], [600, 300]]
    bak = fm.save_config(p, fm.refined_corners(H), extras, H, poly)
    assert bak.read_text(encoding="utf-8") == SAMPLE
    txt = p.read_text(encoding="utf-8")
    assert "# header comment" in txt and "# inline comment" in txt and "# Hive goals" in txt
    cfg = yaml.safe_load(txt)
    assert np.allclose(cfg["calibration"]["H"], H)
    assert cfg["calibration"]["field_points"] == [[0, 0], [144, 0], [144, 144], [0, 144]]
    assert cfg["calibration"]["reference_frame"] is None
    assert len(cfg["calibration"]["extra_points"]) == 2
    assert cfg["floor_polygon"] == poly
    assert cfg["hive_boxes"] == [[915, 95, 180, 190], [1095, 80, 180, 190]]
    assert cfg["overlay"]["clock"] == [865, 950, 190, 90]
    # Saving again replaces, doesn't duplicate.
    fm.save_config(p, fm.refined_corners(H), [], H, poly[:3])
    txt2 = p.read_text(encoding="utf-8")
    assert txt2.count("H:") == 1 and txt2.count("floor_polygon:") == 1 and txt2.count("extra_points:") == 1
    cfg2 = yaml.safe_load(txt2)
    assert cfg2["calibration"]["extra_points"] == [] and cfg2["floor_polygon"] == poly[:3]

    # field_map reads it back.
    assert np.allclose(load_H(cfg2), H / H[2, 2])
    assert np.allclose(to_field(cfg2, _img([[50, 60]])), [[50, 60]], atol=1e-3)
    assert in_floor(cfg2, 1300, 700) and not in_floor(cfg2, 10, 10)
    m = floor_mask(cfg2, (1080, 1920))
    assert m[700, 1300] == 255 and m[10, 10] == 0
    f = FieldMap(cfg2)
    assert f.in_floor(1300, 700) and not f.in_floor(10, 10)


def test_field_map_without_H_or_polygon():
    cfg = {"calibration": {"field_points": fm.CORNER_FIELD, "image_points": _img(fm.CORNER_FIELD).tolist()}}
    assert np.allclose(to_field(cfg, _img([[20, 100]])), [[20, 100]], atol=1e-2)
    assert in_floor(cfg, 0, 0) and FieldMap(cfg).in_floor(5, 5)
    assert floor_mask(cfg, (4, 4)).min() == 255


def test_real_config_copy(tmp_path):
    """Save into a copy of the real session config: every original key survives."""
    from pathlib import Path
    src = Path("configs/broadcast_aus_nats_s1_main.yaml")
    p = tmp_path / src.name
    p.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    orig = yaml.safe_load(src.read_text(encoding="utf-8"))
    corners = orig["calibration"]["image_points"]
    H = fm.fit_H(corners)
    fm.save_config(p, fm.refined_corners(H), [], H, [[0, 400], [1920, 400], [1920, 825], [0, 825]])
    new = yaml.safe_load(p.read_text(encoding="utf-8"))
    for k in orig:
        if k != "calibration":
            assert new[k] == orig[k]
    assert np.allclose(new["calibration"]["image_points"], corners, atol=0.1)
    assert p.read_text(encoding="utf-8").startswith("# Session 1 main wide camera")
