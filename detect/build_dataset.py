"""Merge data/real_labels/* (+ optional data/synth/train) into one YOLO dataset with data.yaml.

  python -m detect.build_dataset --out data/dataset_v1 [--synth data/synth/train] [--synth-max 500]
Real matches go to train/val per their meta.json split (whole matches, never mixed). Synthetic
data only ever goes to train (val stays real so metrics mean something), unless there is no real val.
Files are copied (hardlink attempted first to save disk).
"""
import argparse
import json
import os
import random
import shutil
from pathlib import Path

NAMES = ["robot_red", "robot_blue", "ball"]


def _put(src, dst):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _pairs(images_dir, labels_dir):
    for img in sorted(Path(images_dir).glob("*")):
        if img.suffix.lower() in (".jpg", ".jpeg", ".png"):
            lab = Path(labels_dir) / (img.stem + ".txt")
            if lab.exists():
                yield img, lab


def build(out, real_root="data/real_labels", synth=None, synth_max=None, seed=0):
    out = Path(out)
    for s in ("train", "val"):
        for k in ("images", "labels"):
            d = out / k / s
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    counts = {"train": 0, "val": 0}
    real_root = Path(real_root)
    for md in sorted(p for p in real_root.glob("*") if (p / "images").is_dir()):
        mp = md / "meta.json"
        split = json.loads(mp.read_text()).get("split", "train") if mp.exists() else "train"
        for img, lab in _pairs(md / "images", md / "labels"):
            _put(img, out / "images" / split / img.name)
            _put(lab, out / "labels" / split / lab.name)
            counts[split] += 1
    n_real = dict(counts)
    n_synth = 0
    if synth:
        sp = Path(synth)
        items = []
        for s in ("train", "val"):
            if (sp / "images" / s).is_dir():
                items += [(i, l) for i, l in _pairs(sp / "images" / s, sp / "labels" / s)]
        random.Random(seed).shuffle(items)
        if synth_max:
            items = items[:synth_max]
        for img, lab in items:
            _put(img, out / "images" / "train" / f"synth_{img.name}")
            _put(lab, out / "labels" / "train" / f"synth_{lab.name}")
            n_synth += 1
        counts["train"] += n_synth
    if counts["val"] == 0 and counts["train"] > 0:  # no real val match yet: borrow ~10% of train
        files = sorted((out / "images" / "train").glob("*"))
        random.Random(seed).shuffle(files)
        for img in files[:max(1, len(files) // 10)]:
            lab = out / "labels" / "train" / (img.stem + ".txt")
            shutil.move(str(img), out / "images" / "val" / img.name)
            shutil.move(str(lab), out / "labels" / "val" / lab.name)
            counts["val"] += 1
            counts["train"] -= 1
    lines = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(NAMES)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")
    return dict(out=str(out), train=counts["train"], val=counts["val"], real=n_real, synth=n_synth)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/dataset_v1")
    ap.add_argument("--real", default="data/real_labels")
    ap.add_argument("--synth", default=None, help="e.g. data/synth/train")
    ap.add_argument("--synth-max", type=int, default=None)
    a = ap.parse_args()
    print(build(a.out, a.real, a.synth, a.synth_max))


if __name__ == "__main__":
    main()
