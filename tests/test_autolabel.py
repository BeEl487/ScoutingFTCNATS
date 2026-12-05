import json

import cv2
import numpy as np
import pandas as pd

from detect import autolabel, build_dataset, label_review


def _fixture(tmp_path, n=6, w=160, h=120):
    vid = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), 40 + i * 10, np.uint8))
    vw.release()
    md = tmp_path / "matches" / "M1"
    md.mkdir(parents=True)
    pd.DataFrame(dict(frame=[0, 2, 2, 4], alliance=["red", "blue", "red", "red"], conf=[.9, .9, .2, .8],
                      x1=[10, 20, 30, 40], y1=[10, 20, 30, 40], x2=[50, 60, 70, 80], y2=[50, 60, 70, 80])
                 ).to_parquet(md / "robot_dets.parquet")
    pd.DataFrame(dict(frame=[2], conf=[.7], x1=[100], y1=[60], x2=[110], y2=[70])).to_parquet(md / "ball_dets.parquet")
    return vid, md


def test_autolabel_and_dataset(tmp_path):
    vid, md = _fixture(tmp_path)
    meta = autolabel.export(md, vid, out_root=tmp_path / "rl", every=2, min_conf=0.5, split="val")
    assert meta["images"] == 3 and meta["boxes"] == 4  # low-conf box skipped; frames 0,2,4
    lab = (tmp_path / "rl" / "M1" / "labels" / "M1_000002.txt").read_text().split("\n")
    assert sorted(l.split()[0] for l in lab if l) == ["1", "2"]
    meta2 = autolabel.export(md, vid, out_root=tmp_path / "rl2", every=2, split="train")
    assert meta2["split"] == "train"

    # second match to train, then merge
    autolabel.export(md, vid, out_root=tmp_path / "rl", every=2, split="val")
    (tmp_path / "rl" / "M2").mkdir()
    for k in ("images", "labels"):
        (tmp_path / "rl" / "M2" / k).mkdir()
    cv2.imwrite(str(tmp_path / "rl" / "M2" / "images" / "a.jpg"), np.zeros((10, 10, 3), np.uint8))
    (tmp_path / "rl" / "M2" / "labels" / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (tmp_path / "rl" / "M2" / "meta.json").write_text(json.dumps({"split": "train"}))
    r = build_dataset.build(tmp_path / "ds", tmp_path / "rl")
    assert r["train"] == 1 and r["val"] == 3
    assert "names:" in (tmp_path / "ds" / "data.yaml").read_text()
    r = build_dataset.build(tmp_path / "ds2", tmp_path / "rl", synth=tmp_path / "ds")
    assert r["synth"] == 4


def test_label_review_keys(tmp_path):
    vid, md = _fixture(tmp_path)
    autolabel.export(md, vid, out_root=tmp_path / "rl", every=2, split="train")
    rv = label_review.Reviewer(tmp_path / "rl" / "M1")
    rv.key(ord("\t")); assert rv.sel == 0
    rv.key(ord("c")); assert rv.boxes[0][0] == 1
    rv.mouse(cv2.EVENT_LBUTTONDOWN, 5, 5, 0, None)
    rv.mouse(cv2.EVENT_LBUTTONUP, 30, 30, 0, None)
    n = len(rv.boxes)
    rv.key(ord("x")); assert len(rv.boxes) == n - 1
    rv.key(ord("d")); assert rv.i == 1
    rv.key(ord("a"))
    saved = (tmp_path / "rl" / "M1" / "labels" / "M1_000000.txt").read_text().split("\n")
    assert len([l for l in saved if l]) == 1
