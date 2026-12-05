# Status

_Last updated: 2026-12-05_

## Current milestone
**M1 in progress** on real footage: `videos/matches/preview_Q03_rough.mp4` (Q3: red 19450+11506 vs blue 23636+18359).
Running with the bootstrap CV detector (`pipeline/run_bootstrap.py`, above-normal priority; background step fixed to 47 s). Output: `data/matches/Q03/` (review video at `review/review.mp4`, log `run.log`/`run.err`).

## Done (base code, all unit-tested on fixtures only)
GPU pass (`pipeline/run_match.py`), tracking + whole-match identity, events, metrics, advanced metrics (periods/defense/park),
review video + summary, Streamlit app, auto-labelling + label tool + dataset builder, batch runner, reports/team pages/pick helper,
broadcast overlay + results-screen parser, cross-match gallery, synthetic match generator.

## Known issues / next
1. Two broadcast layouts: score bar top (`configs/broadcast_aus_nats.yaml`, e.g. Q8) and bottom (`configs/broadcast_aus_nats_bottom.yaml`, Q3). Field corner points are rough estimates: calibrate with `pipeline.cli calibrate`.
2. Real detector: run `detect.autolabel` on Q03 output -> fix labels with `detect.label_review` -> `detect.build_dataset` -> `pipeline.cli train`.
3. Wire `metrics/advanced.py` into `pipeline/analyze.py`; apply `corrections.json`; gallery multi-prototype in identity.
4. NVENC unavailable (driver 591 < 610 needed): review videos encode with libx264. Update the NVIDIA driver to fix.
5. Results scan: `python -m ingest.broadcast_parser "videos/FIRST Tech Challenge National Championship.mp4"` -> official scores/breakdowns.
6. `pip install openpyxl` for Excel export.

## Other
- Bootstrap background step fixed (47 s). Q03 main pass started 2026-12-06 ~00:45, above-normal priority.
- Claude Code installed in WSL Ubuntu-22.04 with bypass permissions (WSL can't use the Windows `.venv`; run the pipeline from Windows).
- Decode pipe (bgr24 via ffmpeg stdout) caps at ~15-20 fps: next perf target.

## Waiting on the user
BioBuzz manual (zones, goals, points); review of the Q03 tracking video.
