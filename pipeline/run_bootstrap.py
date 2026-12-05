"""Run the full pipeline on real footage with the bootstrap (CV) detector, then render review.

.venv/Scripts/python -m pipeline.run_bootstrap --video videos/pilot/Q8_pilot.mp4 \
    --out data/matches/Q8_pilot --broadcast configs/broadcast_aus_nats.yaml --meta data/matches/Q8_pilot/match_meta.json
"""
import argparse
import json
import time

import detect.detector as det_mod
from common.config import load_yaml
from detect.bootstrap import BootstrapDetector, median_background


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--broadcast", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--game", default="configs/biobuzz.yaml")
    a = ap.parse_args()
    game, bc = load_yaml(a.game), load_yaml(a.broadcast)
    meta = json.load(open(a.meta))
    t0 = time.time()
    bg = median_background(a.video)
    print(f"background {time.time() - t0:.1f}s")
    boot = BootstrapDetector(bg, bc["calibration"]["image_points"], mask_band=tuple(bc.get("mask_band", (0, 260))))
    det_mod.Detector = lambda *args, **kw: boot  # run_match builds its detector from this module

    from pipeline.run_match import run_match
    perf = run_match(a.video, a.out, game, bc, meta, weights=None, opts={})
    print(json.dumps({k: perf[k] for k in list(perf)[:8]}, default=str))
    from review_ui.render import render_review
    from review_ui.summary import write_summary
    render_review(a.video, a.out, game, bc)
    write_summary(a.out)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
