"""Fast preview of a match segment: bootstrap detector, no OCR/embeddings, then review video + summary.

.venv/Scripts/python -m pipeline.quick_preview --video videos/matches/preview_Q03_rough.mp4 \
    --out data/matches/Q03_preview --broadcast configs/broadcast_aus_nats_bottom.yaml \
    --meta data/matches/Q03/match_meta.json --start 20 --duration 30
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
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--no-render", action="store_true", help="skip the old review video (track.slots renders its own)")
    a = ap.parse_args()
    game, bc = load_yaml(a.game), load_yaml(a.broadcast)
    meta = json.load(open(a.meta))
    t0 = time.time()
    bg = median_background(a.video, n=40, start=a.start, duration=a.duration)
    boot = BootstrapDetector(bg, bc["calibration"]["image_points"], mask_band=tuple(bc.get("mask_band", (0, 260))))
    det_mod.Detector = lambda *args, **kw: boot
    from pipeline.run_match import run_match
    run_match(a.video, a.out, game, bc, meta, weights=None,
              opts=dict(start=a.start, duration=a.duration, ocr=False, embed=False))
    print(f"pass1+analysis {time.time() - t0:.0f}s", flush=True)
    if a.no_render:
        return
    from review_ui.render import render_review
    from review_ui.summary import write_summary
    render_review(a.video, a.out, game, bc, start=a.start, duration=a.duration)
    write_summary(a.out)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
