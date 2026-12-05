# Status

_Last updated: 2026-12-05_

## Current milestone
**M1 in progress** on **Q01** (red 35755+11147 vs blue 11148+29550, final 59-139). Full match runs in ~2 min end to end
(`.venv/Scripts/python -m pipeline.quick_preview --video videos/matches/Q01.mp4 --out data/matches/Q01 --broadcast configs/broadcast_aus_nats_s1.yaml --meta data/matches/Q01/match_meta.json --start 0 --duration 175`).
Output: `data/matches/Q01/review/review.mp4` + `summary.md`. Detection quality is still poor (bootstrap CV detector); latest re-run with Q01 field corners not yet reviewed.
Q03 runs were stopped (superseded by Q01).


## Overnight plan (2026-12-06, user asleep; hourly check-ins do the work)
Facts from the user: our team **11143**; 1 point per ball, a completed hive = +20 (score-bar "n /7" = completed hives, NOT balls); there is also a **garden** element (read the game manual: ftc-resources.firstinspires.org/ftc/game/manual). Main goal: data on OTHER teams.
1. Batch: fix failures (Q07: KeyError 'red' in score-bar reading, top layout), then re-run all with --force once code is final.
2. Plausibility: makes vs score-bar steps (balls = score delta - 20 x hive completions - other points) and official finals; flag bad values in a Data quality column.
3. Tracking: score vs mouse-follow labels (data/labels/follow, 8 passes), iterate params, keep improvements.
4. Ball counting: calibrate with 1 pt/ball + 20/hive; read garden rules from the manual.
5. Strategy: defense/offense time, cycle times, consistency, auto-route compatibility, Picks tab (complement 11143).
7. **RP (ranking points):** a completed hive also earns an RP (user). Read the manual for every RP rule (hive, garden, others), detect them per match from the score bar / results screen (ingest/broadcast_parser) and put RP per team/match in Excel.
8. **Excel is the priority view:** ball accuracy per team (in vs out, %), colour-coded with configs/thresholds.yaml; lots of accurate, plausible data; tidy layout.
9. **Plausible auto paths + always tracked:** every robot must have a position every frame (estimate when hidden), never outside the field (clamp/reject), no teleports; flag paths that fail these checks instead of showing them.
6. Screenshots per match in data/scouting/screenshots/<match>/, workbook tidy (tabs only via tools/excel_merge_tabs.ps1).


### Overnight progress (updated 04:50)
- Done: manual scoring/RP in configs/biobuzz.yaml; top-layout score bar; official results screen reader (ingest/results_screen.py -> data/scouting/official_results.csv, 20/21 clipped matches read, all sums check); OPR/npOPR; RP + data grades (reports/match_quality.py); strategy + Picks tab (reports/strategy.py); screenshots (reports/screenshots.py); time-segmented identity (track/seg_identity.py) + fuzzy plates; plausible paths, every team positioned every frame.
- Tracking vs user's mouse labels (tools/eval_tracking.py): identity 31% -> 64%, within 80 px 18% -> 43%.
- 01:20 findings: (1) detector alliance colour (detect/bootstrap.py red/blue HSV) calls blue robots RED ~95% of the time -> colour votes mislead identity; fix the blue HSV range / use bumper strip, or keep w_col=0. (2) Fuzzy plates: 3-5x more reads, ~87% correct on labelled robots. (3) BUT re-run of Q02-Q05 (fuzzy plates + OCR every 3 + near-wall floor -40 px) scored identity 47% (vs 64% before); offline: w_col=0,w_keep=8 -> 51%. Suspect the near-wall tolerance added junk detections; test reverting it first (track/slots.py floor test) and re-score with tools.eval_tracking.
- 04:50: regression fixed (plate cap). All 21 matches re-run OK; tracking vs labels 69% identity / 49% within 80 px / 70 px median. Official results for 24 matches; TIPs consistent 42/42; calibrated makes (3.5 balls/TIP). Workbook merged incl. Picks. Grades A29 B34 C21.
- 05:00: bumper-strip colour test (tools/bumper_probe.py): 53-58% right vs labels = no signal at broadcast distance; colour stays low weight. To check with the user: in some matches (e.g. Q18) all four auto starts are on the camera side - real layout, or do cameras A/B have different field orientation in calibration?
- 05:45: Match log has a Screenshots link per row; Excel merge now cleans up an Excel it left running (it had locked the stats copy). Workbook re-merged, photos kept.
- 07:15 wrap-up: workbook verified, morning summary sent. Decisions asked of the user: (1) auto start sides / camera field orientation, (2) more mouse-follow passes, (3) whether to cut clips for Q11-Q14.
- Next (morning): blue/red colour unsolved (video colour unreliable); more mouse labels would let identity tuning generalise; Q11-Q14 have official results but no clips.
- Old next: fix regression above; full --force --reuse-dets re-run of all matches; balls-per-TIP from official HIVE points; merge tabs into OneDrive workbook; scan VOD for Q11-Q14/Q27+ results.

## Done (base code, all unit-tested on fixtures only)
GPU pass (`pipeline/run_match.py`), tracking + whole-match identity, events, metrics, advanced metrics (periods/defense/park),
review video + summary, Streamlit app, auto-labelling + label tool + dataset builder, batch runner, reports/team pages/pick helper,
broadcast overlay + results-screen parser, cross-match gallery, synthetic match generator.

## Match clips (ingest/split_vod.py): DONE
- **22 clips with field footage** in `videos/matches/`: Q01-Q10 and Q15-Q26 (about 173 s each: 5 s before the clock starts, 158 s match, 10 s after). Index `data/matches/matches.csv`, per-match `data/matches/<id>/match_meta.json` (`match_start_in_clip_s` = where the clock first reads 2:30 inside the clip), boundaries `data/schedule/segments.csv`, check sheets `data/schedule/verify/<id>.png`.
- **Not cut:** Q12 and Q14 were played on Field 2: the broadcast shows only a full-screen clock graphic, no robots (listed in matches.csv as `NOT CUT`). **Q11 and Q13 are not in the stream at all.** The VOD ends at Q26 (rankings screen: 26 of 63 played).
- **Teams/scores are missing** in matches.csv and most meta files: the ftcscout API times out from here (403 without a User-Agent, then read timeouts). Team numbers and official scores for Q1-Q26 are also on the closing results/rankings screen of the VOD (~14400 s) if the web stays down. `cut` merges into existing meta files, so fill `data/schedule/schedule.csv` and re-run `python -m ingest.split_vod cut` (no `--force`, no re-cutting).
- **Clock:** static 2:30, then auto 2:30->2:00 (30 s), a 0:08->0:00 transition (8 s), then teleop 2:00->0:00 (120 s). A match is 158 s. Clock overlay boxes (1920x1080, x,y,w,h): bottom layout `865,950,190,90`, top layout `865,125,190,90`; match label `1100,825,480,65` (bottom) / `1100,0,480,65` (top). Full-screen Field 2 clock: `520,400,880,440`. The score bar is at the bottom for Q01-Q04 and at the top from Q05 on.
- **Camera:** one wide shot of the field, angled from one side; the position changes between sessions (compare Q10 and Q26), so calibrate per session. In the teleop period the clock was read on about 106 of 120 seconds per match (the rest are occlusions/cutaways), so cutaways and replays are rare inside a match. No cutaway replays were seen in the spot-checked frames.
- **Suggested pilot:** Q10 (`videos/matches/Q10.mp4`), clip time **66-126 s** (teleop, match clock about 1:38 down to 0:38). Wide shot held, all 4 robots visible in frames at 66, 96 and 126 s. Q26 at clip 60-120 s also works. Full walkthrough for another laptop: [SPLIT_VOD_GUIDE.md](SPLIT_VOD_GUIDE.md).

## Overnight batch
Double-click `tools/overnight.bat` (or `.venv\Scripts\python -m pipeline.overnight`, `--dry` for the plan): reads teams from the score bar, picks the mask band per layout, runs every match except Q01, refreshes Excel, sends one Telegram message. Log `data/overnight.log`.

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
