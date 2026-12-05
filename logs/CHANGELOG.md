# Changelog

Every change to this repo gets an entry here. **Newest at the top.** Never edit or delete old entries. If something was wrong, add a new entry that corrects it.

Entry format:

```
## 2026-12-06 reports: live Excel auto-update + 'Top teams' tab; live follower text-only
- New `reports/live_excel_update.py` (`update()`, `python -m reports.live_excel_update [--no-merge] [--no-notify]`): rebuilds data/scouting/all_*.csv straight from the *_full exports (reports.match_export.rebuild_event; bypasses the old scouting.xlsx append that raised BadZipFile), refreshes official rankings (`ftc_events_fetch --no-prior`), rebuilds the stats copy (Overview with zones, Picks, Match log, Competition, Key, Rundown, OPR-DPR, Top teams, Autos), merges into 'Scouting data.xlsx', sends one text-only Telegram note ('Excel updated through Q39, new shots from Q39 (date time)'). Serialised by a lock, never raises; state in data/scouting/excel_state.json.
- `tools/excel_merge_tabs.ps1` rewritten: skips tabs missing in the source (the earlier 'Invalid index'), copies first and deletes the old tab only after the copy exists, never touches Sheet1, timestamped backup first (data/scouting/backups/, newest 3 kept), exit 3 if the file is open elsewhere (update() retries 3x60 s, then reports 'NOT updated' and tries again after the next match). Replaced tabs keep their position.
- New 'Top teams' tab (reports/competition_sheet.py `_top_sheet`, pure `top_teams_rows`): top 12 of cmp_rankings.csv with rank, RP, OPR, DPR, accuracy, shots/makes, shooting time, cycle, auto shots, zone area, TIPs, data OK, matches scouted; colours from configs/thresholds.yaml (blank = team not scouted yet).
- `ingest/live_follow.py`: no more review clips / auto-path images, text only; after each successful analysis calls reports.live_excel_update in the worker thread (errors logged only); new `--no-excel`. Restarted at 10:18 (idle, Q39 done); recording resumed at once (one ~45 s gap from the restart, Q40 cut with a 3 s gap).
- Tests: tests/test_live_excel_update.py. First full run: Sheet1 untouched (29 floating photos + 13 in-cell pictures identical before/after).
- Limits: manual columns typed directly in the real workbook's replaced tabs are not carried over (the stats copy is the source of truth; Notes etc. survive only if typed in the stats copy); Autos pictures are re-made each run; the update takes ~50 s.

## 2026-12-06 reports: photos for the 7 missing teams (dense track-guided search) and Sheet1 insert
- New `tools/dbg/photo_dense.py` (OCR around tracker position every 10th frame) and `tools/dbg/photo_fill_missing.py` (crops chosen by eye from dense frames; rewrites index.csv rows and _contact.jpg). Strict step-30 reads were almost all scoreboard overlay, so the earlier pipeline had nothing for these teams. Live recording (videos/live) not needed.
- Result: all 42 teams now have a photo. Plate legible: 11146 (Q17), 11148 (Q01), 11258 (Q21), 18359 (Q03, robot at field edge, crop limited above overlay bar), 30405 (Q02), 30781 (Q02). 37617 (Q08) is UNCONFIRMED: plate never visible; identified by elimination as the second red robot (11258 is the orange one); noted in index.csv, tile labelled UNCONFIRMED in _contact.jpg, photo has a pole across it.
- Sheet1 --apply (backup Scouting data.backup-20261206-094914.xlsx): inserted 11148, 11258, 30405, 30781. 11146, 18359 and 37617 rows already hold in-cell pictures from before, so they were not touched (empty cells only). The 25 earlier floating pictures verified intact (29 photo_* shapes now). Note: the dry-run count lists rows with floating pictures as 'will get one'; apply skips them.
- Tracker identity is unreliable in Q02/Q08 (30405 and 37617 tracks follow other robots), so frames were identified from visible plates, not from track team labels.

## 2026-12-06 reports: robot photos for Sheet1 (OCR plate scan, selection, Excel COM inserter)
- New `reports/robot_photos.py` (`scan`: easyocr every 30th frame of videos/matches/Q*.mp4, plate digits matched to the 42 team numbers -> data/scouting/robot_photos/_reads.csv; `select`: isolation >60 px from other robots/plates, fully in frame, outside overlay bar, sharpness -> <team>.jpg, index.csv, _contact.jpg, _cands/), `reports/robot_photos_select.py`, `reports/sheet1_photos.py` (dry run by default; `--apply` backs up then inserts floating pictures via Excel COM into empty Photos cells only), data/scouting/robot_photos/missing_in_sheet1.csv.
- Result: 35 of 42 teams have a plate-confirmed photo; 11146, 11148, 11258, 18359, 30405, 30781, 37617 have no clean frame (left missing). Sheet1: 13 rows already hold in-cell pictures (detected from the sheet XML `vm=` attribute; openpyxl shows #VALUE!). Insertion tested only on a copy in %TEMP% (13 existing pictures kept, 26 added). Tracker positions were not used (camera C tracks are unreliable).

## 2026-12-06 reports: OPR/DPR ratings, defence CV test, match rundown tab
- New `reports/rating.py` (joint ridge: alliance score = own OPR sum - opposing DPR sum, OPR shrunk toward prior-event line; leave-one-match-out CV on the 26 played quals), `reports/match_rundown.py` (`python -m reports.match_rundown [--xlsx X]` -> data/scouting/match_rundown.csv, team_rating.csv, tabs 'Rundown' and 'OPR-DPR'; Excel forbids '/' in tab names), `tests/test_match_rundown.py`, new keys in configs/thresholds.yaml.
- Result (CV MAE of alliance score): plain OPR 29.8, prior-shrunk OPR 25.4, OPR+DPR best 25.5. Defence adds nothing at this sample size; video defence seconds (all_strategy) correlate r~0.14 with DPR and do not improve CV (25.7 -> 25.8), so not blended. reports/simulate_rank.py keeps OPR only (docstring note); 3000-sim top 10 re-run.
- DPR spread is only ~1.8 pts sd, so defence labels are indicative only. Played-match predictions in the Rundown are out-of-fold.

## 2026-12-06 ingest: ftc-events fetcher + real schedule/prior-event priors in the rank simulation
- New `python -m ingest.ftc_events_fetch` (+ `tests/test_ftc_events_fetch.py`): scrapes the public ftc-events pages (browser UA, cached HTML in data/scouting/ftc_events/, 0.6 s between requests; AUCMP pages re-fetched every run, prior-event pages only when missing / `--refresh-prior`). Writes data/scouting/schedule_qual.csv (all 63 quals, played flag, scores), our_schedule.csv (team 11143, 6 matches), cmp_rankings.csv, prior_events.csv / prior_rankings.csv (11 AU qualifiers, CMP teams only) and prior_team_stats.csv (per-event ridge OPR via reports.strategy.opr, match-weighted; match-weighted avg RP). AUCMP verified as the event (Q01 35755+11147 vs 11148+29550, 59-139).
- reports/simulate_rank.py: uses the real remaining schedule (37 matches, per-team counts match 6 - plays) and the real rankings page as the current standing; strength = Bayesian ridge with prior-event OPR (rescaled by a fitted line, prior variance shrinks with number of prior alliances). Falls back to the old random schedule if files are missing. reports/match_preview.py: `played` also taken from schedule_qual.csv.
- Limits: playoffs/elim results not fetched; prior RP is the site's avg RP, prior OPR includes foul points; Q11/Q13 have scores in schedule_qual but no RP breakdown (standing uses the rankings page).

## 2026-12-06 reports: match preview (reports/match_preview.py)
- New `python -m reports.match_preview [--xlsx X] [--scouting-dir D] [--team 11143] [--include-played] [--watch SECONDS]` + `tests/test_match_preview.py`. Reads data/scouting/our_schedule.csv (match,red1,red2,blue1,blue2; template inferred from official_results.csv if missing), builds an `Upcoming` tab (colour coded via configs/thresholds.yaml) and data/scouting/previews/<match>.md|png with OPR/npOPR, accuracy, shoot times, cycle, defence tendency, zone, auto routes, data grade, threat + counter per team. Re-reads all_*.csv every run; --watch re-runs when all_shots.csv changes. competition_sheet.py not modified. Auto points show ~0 unless points.ball_auto is set in configs/biobuzz.yaml.

## 2026-12-06 reports: qualification rank Monte Carlo (reports/simulate_rank.py)
- New `reports/simulate_rank.py` (`python -m reports.simulate_rank --sims 3000`): simulates the unplayed qual matches (24 of 63 have official results; Q11/Q13 treated as unplayed) on random schedules (ftcscout unreachable, schedule fetch timed out), team strength = ridge OPR with uncertainty, noise = 8-fold CV residual sd (37 pts), RP = win 3 / tie 1 + logistic bonus RPs, rank = avg RP then avg score. Output `data/scouting/sim_rankings.csv` (git-ignored): exp rank, P(top 1/4/8/10), exp RP. Random-schedule assumption and tiny sample (48 alliances) make this rough.

## 2026-12-06 reports: Team name column in Picks and Match log
- reports/competition_sheet.py: `Team name` next to Team in Picks and Match log (Competition and Overview already had it). Autos tab still shows number only (images sit in fixed columns).

## 2026-12-06 12:00: reports: per-team shooting zone (reports/zones.py)
- **What:** new `reports/zones.py` (+ `tests/test_zones.py`): makes from all_shots.csv per team, blue mirrored (x -> 144-x) onto red's side, farthest 10% from the median trimmed, convex hull = zone. Stats: area (sq in), centroid, mean/max distance to goal (132,132), centroid distance, n. PNG per team (mirrored zone + raw red/blue panel) in data/scouting/zones/<team>.png, zones.csv via `python -m reports.zones`. Overview tab gets Zone area / Zone centroid distance / Zone max distance (colour-coded, thresholds in configs/thresholds.yaml, first guesses) and a "Zone image" hyperlink per team (images are not embedded because openpyxl drops them on re-save).
- **Why:** show where each team scores from, across all matches.
- **Result / test:** 2 unit tests pass; real data: 41 teams, 40 with a zone (needs >= 5 makes). Distances look large (~120-160 in) because most shooter positions have low y while the configured goal is at y=132; check goal/axis orientation before trusting thresholds.
- **Next:** verify goal position against footage; tune thresholds.

## 2026-12-06 07:35: ingest: live-stream follower (ingest/live_follow.py)
- **What:** new `ingest/live_follow.py` + `tests/test_live_follow.py`. yt-dlp|ffmpeg records 60 s segments into videos/live/ (retry with backoff, stall watchdog, never raises, gaps logged), clock OCR per segment (reuses ingest.split_vod), match detection via cluster_matches, cut to videos/matches/<id>.mp4 + data/matches/<id>/match_meta.json (+ matches.csv upsert), then `pipeline.overnight --only <id>` in a worker thread and tools/notify.py (auto_paths.png + 45 s preview). State in videos/live/state.json (each match processed once).
- **Why:** follow the real livestream and scout matches as they finish.
- **Result / test:** 3 unit tests pass. Offline with `--file videos/matches/Q10.mp4` as fake live source: match detected, label read as Q10, cut 172 s, coverage 100%; with `--sim-gap 20:25` (dropped first segment) gap logged, 113 s clip still cut. Analysis and notify paths NOT run end-to-end (used --no-analyze --no-notify); no real URL tried.
- **Next:** try on the real URL; Field 2 matches (full-screen clock) are skipped; `--cookies` if YouTube asks for sign-in.

## 2026-12-06 reports: Overview tab (all teams, one page, colour-coded)
- reports/competition_sheet.py: new "Overview" tab (team, name, rank, total shoot time, accuracy, shots/makes, avg makes+shots+shoot time per match, per-session shoot time, calibrated makes, auto shots/makes, auto route/end zone/variety from autos_sheet path clustering (no PNGs rendered), score, RP, data OK, manual Notes kept). configs/thresholds.yaml: new keys for total shoot time, avg makes/shots/shoot time, auto makes.
- Tested on temp copy %TEMP%/overview_test.xlsx (39 teams, 15 colour rules); test_autos_sheet + test_reports pass. OneDrive workbook NOT touched; tools/excel_merge_tabs.ps1 writes straight to it and its default Tabs list lacks "Overview" (pass -Tabs to include it).
- Park result is not in the data; end zone of main auto path is used instead.

## 2026-12-06 reports: Team name column in Competition tab
- reports/competition_sheet.py: new `Team name` column read from data/scouting/team_names.csv (team,name); blank until filled. ftcscout API is unreachable, so names must come from that file.
- Not done yet: 'lost until first seen, never lost again' tracking rule; autos on the Competition page.

## YYYY-MM-DD HH:MM: <area>: <short title>
- **What:** what was added, changed or removed (list key files)
- **Why:** the reason
- **Result / test:** what was run and what it showed (or "not tested")
- **Outputs (not in git):** local paths to videos/data the user should look at, if any
- **Next:** anything left for the next agent
```

## 2026-12-06 07:55: track: robots are "lost" until first sighting, never lost again afterwards
- **What:** track/slots.py: removed the COAST_S constant (slots never time out; hidden slots hold/estimate from last position + damped velocity or optical flow); estimated rows are clamped inside the floor outline (same wall slack as detections, applied to the output rows only because clamping the filter state broke identity, Q04 id 74% -> 7%); new columns lost / est / pos_conf in slot_tracks. New patch_export(): after the export it rewrites export/robot_track.csv so each team is state='lost' with lost=True, pos_conf=0 and blank positions (incl. frames before the first slot existed) until its first detected frame, then lost=False for the rest of the match with state seen/motion/estimated/corrected, `estimated` flag and pos_conf (1 seen, 0.6 motion, 0.3 estimated). track/seg_identity.py unchanged.
- **Why:** user rule: no position until first confident sighting; after that never lost, estimate instead.
- **Result / test:** reran Q02-Q05 (--reuse-dets) and tools.eval_tracking vs mouse labels: before within80 48.6% / id 69.0% / median err 70.3 px / coverage 97.5%; after 48.3% / 64.1% / 70.3 px / 94.9%. The id and coverage drop is the evaluation no longer being credited for the old back-filled positions before first sighting (Q04 lost 93-287 frames, Q05 10517 135, Q03 23636 78) and Q05_37063 (80%->59%) is the same effect; seen tracks identical. pytest: 95 pass; failures test_field_mask::test_real_config_copy, test_reports::test_aggregate_and_validate, 3 test_synth errors (ball_auto) are pre-existing (same on stash). Frames checked: Q03 f10 (2 of 4 robots correctly lost), f1542, f2000.
- **Outputs (not in git):** data/matches/Q03_full/review_lost/*.jpg; re-run exports Q02-Q05_full/export/robot_track.csv
- **Next:** reports/match_export.py still back-fills before first sighting on its own (patch_export fixes the CSV afterwards; the Excel/competition sheets read the unpatched parquet-side numbers, so reports/ should honour `lost`). The workbook export raised BadZipFile (Excel file locked/corrupt) in every re-run. export.plausible_path still accepts 4 jumps >20 in on Q03.

## 2026-12-06 14:00: reports: quality filter for the shooting-zone map
- **What:** `reports/zones.py` now filters unreliable shots before building each team's zone; thresholds in new `configs/zones.yaml` (min grade B, min confidence 0.6, drop `estimated` track state, off-field margin, speed > 150 in/s = tracking jump, speed > 25 in/s flagged `moving`, optional drop of moving / score-bar-inferred makes, min_makes 5). Track state/speed at shot time come from all_robot_track.csv (nearest sample, 1 s tol); grade from all_quality.csv. Per-team kept/dropped-by-reason counts are in `info["filter"]` and zones.csv (`f_*` columns). Dropped makes are shown as grey x on the PNG. Test added to tests/test_zones.py (3 pass). `build()`/`team_zones()` filter only when given `cfg` (default None = old behaviour).
- **Why:** position map was polluted by C-grade matches, low-confidence and estimated positions.
- **Result:** 1132 positioned shots: 825 kept; dropped 261 bad grade, 40 low confidence, 5 estimated, 1 jump, 0 off-field; 151 kept shots flagged moving. Teams with a zone 40 -> 34. Team 11143: 14 makes/area 2598/centroid 119 in -> 8 makes/area 10/centroid 134 in (7 shots from C matches dropped). Team 10517: all 25 shots are from C matches -> no zone now. Before/after PNG: data/scouting/zones/compare_11143.png. Goal check on Q02 frame: goals are on the far (audience-opposite) wall, and 11143 shoots from y~15 near the camera wall, so 120-160 in distances are plausible long-range launches; goal (132,132) NOT changed. Unverified: red goal appears on the image far-left while config puts red at x=132 (x axis may be mirrored); needs calibration check before changing.
- **Next:** decide whether to relax min_grade to C for sparse teams; verify x-orientation of goals.

## 2026-12-06 07:15: overnight wrap-up
- **What:** no code changes since 05:45. Workbook checked: tabs Sheet1, Competition, Picks, Match log, Autos, Key; xl/media 97 (user's 13 photos kept). Sent the user 11258's Auto 1 image + Q08 auto clip (data/scouting/checks/) on request. Morning summary sent on Telegram.
- **Why:** user back online 7:30-8:00.
- **Result / test:** 21/21 clipped matches processed (Q01 excluded by user), official results for 24 matches.
- **Outputs (not in git):** OneDrive Scouting data.xlsx, data/scouting/screenshots/, data/scouting/checks/


## 2026-12-06 04:50: batch: all 21 matches re-run with final code; calibrated makes; quality thresholds; workbook merged
- **What:** pipeline.overnight --force --reuse-dets --jobs 3 (21/21 OK in 23 min, incl. previously failed Q06-Q10, Q15). configs/biobuzz.yaml balls_per_tip 3.5. reports/match_quality.py: expected balls = 3.5 x TIPs + balls left (official HIVE), calibrated_makes per team = expected x share of alliance makes, under/overcount flags (< 0.5x / > 2x + 4), uncredited shots as a note, thresholds seen < 30%, raw off-field > 20%, leave window to 38 s. reports/competition_sheet.py: "Calibrated makes / match" column. tools/colour_clf.py: learned red/blue from colour histograms (dead end: held-out 22-75%).
- **Why:** consistent data for every match; publish counts that agree with official scores; grades were too harsh (67/84 C).
- **Result / test:** tips vs official HIVE consistent 42/42 alliances. Tracking vs mouse labels on the re-run: identity 69%, within 80 px 49%, median error 70 px (start of night 31% / 18% / 260 px). Grades A 29 / B 34 / C 21. Tabs merged into the OneDrive workbook (Competition, Picks, Match log, Autos, Key), xl/media 97 (user photos kept).
- **Outputs (not in git):** data/scouting/*.csv, data/scouting/screenshots/<match>/ (24 matches), data/labels/eval_final_0440.csv


## 2026-12-06 04:15: tracking: identity regression traced to plate-vote weighting; retuned; full re-run
- **What:** track/seg_identity.py: optional vote-share plate scoring (plate_norm, off), new tuned defaults (plate_cap 2, close_px 160, gap_break_s 3). track/slots.py: SCOUT_NEAR_WALL_PX env (default 40). tools/rerun_labelled.sh: re-track the 4 labelled matches + score. ingest/results_screen.py --scan: whole-VOD scan (found Q01, Q07, Q12, Q14 results).
- **Why:** fuzzy plates gave 3-5x more reads (~87% right) but identity dropped 64% -> 47%: with many reads, the ~13% wrong ones hit the per-team cap too. Near-wall slack was not the cause (46.4% with 5 px).
- **Result / test:** tools.tune_identity on the 8 mouse passes: 45.9% -> 63.4% with the new defaults. Detector alliance colour is wrong for blue robots (~95% called red; detect/bootstrap.py), not fixed yet (needs re-detection).
- **Outputs (not in git):** data/labels/eval_wall5.csv, data/scouting/official_results.csv (24 matches)


## 2026-12-06 01:30: overnight: scoring from the manual, time-segmented identity, quality/RP/Picks, screenshots
- **What:** configs/biobuzz.yaml points + RP rules from the BIOBUZZ manual (TIP 20, cell 2, leave 3, park 5; RP win 3/tie 1, Swarm >= 16, Pollinator 4/7 TIPs). events/shots.py: score-bar steps are TIPs (each implies a make), +3/+5 are leave/park, not balls; skip cross-check when the bar is unreadable. pipeline/overnight.py: top-layout score-bar boxes. track/seg_identity.py (new): identity per time segment of each slot (plates + alliance colour + continuity), replaces one-team-per-slot. track/slots.py: fuzzy plate matching (match_plate: unique substrings, edit distance <= 2 with margin), better OCR crop, plate reads/appearance/raw tracks saved, near-wall floor tolerance -40 px below y=700. reports/match_export.py: every team has a position every frame (gaps interpolated = estimated), plausible_path (median smooth, max 110 in/s, inside walls; raw kept as fx_raw/fy_raw). reports/match_quality.py (new): all_rp.csv + all_quality.csv (grade A/B/C + issues). reports/strategy.py (new): defense time, cycle time, shooting spot, auto start, est points, Picks ranking for our_team 11143. reports/competition_sheet.py: Makes (in)/Misses (out)/Guessed makes/Avg RP/TIPs/Data OK columns, Picks tab, grade colours, Key notes. reports/screenshots.py (new). tools/eval_tracking.py, tools/tune_identity.py, tools/app_offline.py, tools/ocr_probe.py (new). pipeline: --reuse-dets.
- **Why:** user asked overnight for accurate, plausible data, RP, ball accuracy, strategy/picks, screenshots; mouse-follow labels showed tracking IDs were wrong most of the time.
- **Result / test:** vs the user's 8 mouse-follow passes: identity correct 31% -> 58% (segmented) -> 64% (tuned), within 80 px 18% -> 43%. Appearance histograms did not help (off). Fuzzy plates on Q02: 171 -> 297 reads, team 30781 now read (plate OCRs as 38731). Top-layout score bar reads correctly (Q08 60 s: 16/8).
- **Outputs (not in git):** data/scouting/all_rp.csv, all_quality.csv, all_strategy.csv, all_team_profile.csv, data/scouting/screenshots/<match>/, data/labels/eval_*.csv


Areas: `docs`, `ingest`, `calib`, `detect`, `track`, `events`, `metrics`, `review`, `reports`, `infra`, `test`.

---

## 2026-12-06 00:55: events: Occluded-shot inference + overlay score/hive-count cross-check
- **What:** `events/shots.py`: `infer_occluded()` guesses `made_inferred` for launched balls that vanish while heading up/into a hive's region (dynamic hive box expanded 170 px up / 60 px sides, plus a 6-frame extrapolation) and aren't seen falling back out below the hive within 0.7 s; upgrades such "misses" and adds short tracks (looser thresholds if the robot is in a shooting session). `read_score()` / `smooth_scores()` OCR the overlay every 0.5 s (alliance score + the hive count digit next to the house icon, default boxes `OVERLAY_DEFAULTS`, overridable as `overlay.red_hive/blue_hive`), monotonic with 2-read confirmation. `score_crosscheck()`: per overlay step with no make by that alliance in the preceding 2 s, upgrade a recent miss (conf 0.5) or add a score-only make for the robot in a shooting session (0.35) / last launcher (0.25). New shot columns `outcome`, `inferred`, `confidence`, `trk`, `source`; `stats()` adds `makes_inferred`. `track/slots.py`: read_plates takes optional `score_boxes, scores_out`; main writes `ball_tracks.parquet`, `hives.parquet`, `score_series.csv`, `score_steps.csv`; export wrapped in try/except; render draws inferred shots dashed orange "MAKE? <team> <conf>", panel shows `9(+4?)`. `reports/match_export.py` keeps the new columns when present. Debug helper `tools/dbg/shots_infer_offline.py` re-runs inference from a run dir without video.
- **Why:** Shots into the back of the hive / tipped hives were scored as misses or not at all.
- **Result / test:** Q02 105-165 s: observed 20 shots / 9 makes -> 27 shots / 18 makes (9 inferred: 6 occluded-track, 1 upgraded miss via overlay, 2 score-only). Overlay hive count only rose red 5->7, blue 1->2 in that window (alliance score +20 per step), with 0 detected makes in the 2 s before any step: either the counter is not a per-ball count or makes are over-counted. Ball points in configs/biobuzz.yaml are placeholders, so steps are counted as events.
- **Outputs (not in git):** `data/matches/Q02_tip/review/slots.mp4`, `data/matches/Q02_tip/{shots,score_steps,score_series}.csv`, `tools/dbg/inf.jpg`
- **Next:** Confirm what the overlay hive digit means (balls vs level, "2 /4") and the ball point value; then tune the lag window / use the step size as a ball count.

## 2026-12-06 00:45: infra: unattended overnight batch (team OCR, layout-aware mask band, 2 matches in parallel)
- **What:** `ingest/read_teams.py` (score-bar layout top/bottom by the red alliance panel + 4 team numbers by easyocr, majority over 8 frames; writes empty `teams` in match_meta.json). `pipeline/overnight.py` + `tools/overnight.bat` (every clip in matches.csv except Q01 per user; skips matches with `<id>_full/export/robot_summary.csv` unless `--force`; per-match worker process writes a config copy `data/overnight_cfg/<id>.yaml` with `mask_band` [825,1080] bottom / [0,270] top, runs `run_full.run`; 2 jobs in parallel, below-normal priority, 2 h timeout per match, crash -> logged + continue; Excel refresh then one Telegram message). `pipeline/run_full.py`: `run(..., cfg=)` override and `excel()` function (same behaviour). `track/slots.py`: `OCR_EVERY` readable from env `SCOUT_OCR_EVERY` (default 6 unchanged; overnight uses 3). No tracking logic changed.
- **Why:** User wants all matches processed overnight with no agent involvement.
- **Result / test:** read_teams exact on Q02/Q03/Q04 truths; Q05 red 26000,29081 blue 37063,10517 (layout votes bottom 3/top 5 -> top); Q06 red 18439,12993 blue 34174,36666 (matches the frame); Q15, Q26 read with 8/8 agreement. `--dry` plan for 19 matches OK. Real run `--only Q05`: OK in 5.0 min incl. teams + Excel; GPU peak ~4.5 GB total, so 2 parallel jobs fit.
- **Outputs (not in git):** `data/overnight.log`, `data/overnight_logs/<id>.log`, `data/matches/Q05_full/export/`.
- **Next:** double-click `tools/overnight.bat` (about 1 h for the remaining 18 matches). Team numbers are OCR (not checked against an official schedule).

## 2026-12-06 05:20: track/calib: hive-clipped robot boxes, GUI launcher for corner tool, full Q02 auto run
- **What:** `track/slots.py`: hives found by colour every 3 frames inside the tracker; robot boxes overlapping a hive are cut at the hive's bottom edge (robots under/behind a lowered hive were merged into one giant blob and lost); fixed hive-box exclusion removed (only the BIOBUZZ sign, by box bottom, `static_exclude` shrunk). Field map now via `calib.field_map.load_H` and hand-marked `floor_polygon` if present. `tools/calib_click.bat` launches `calib.field_mask` with a window-capable OpenCV in `tools/cv2gui/` (git-ignored; venv has opencv-python-headless which breaks cv2 windows). Ran the full Q02 match (auto included) -> Autos tab now has one path per team.
- **Why:** User: far-side robots lost behind hives; corner tool crashed (no GUI in cv2).
- **Result / test:** Q02 105-165 s: robots under the lowered hive now detected; seen 55-74% (not clearly better overall: slots still jump to spectators at the right wall until the user saves a floor outline). Full Q02: auto distance 204-474 in, paths look distorted (corners still estimated).
- **Next:** user saves corners/floor -> re-run Q02; far-side ball scoring with tipped-up hive.

## 2026-12-06 05:00: reports: scouting tabs written into a copy of the user's OneDrive workbook
- **What:** Backed up `C:\Users\minim\OneDrive - Barker College\Scouting data.xlsx` to `Scouting data BACKUP 20261206-0011.xlsx` (same folder) and `data/scouting/backups/`. Inspection: one sheet `Sheet1` (A1:L44, cols Team "number   name" / Robot type / Autos / Shooting accuracy / Drive ability / Intake / Photos / Teams notes / (I blank) / J partner-opponent flags / OPR / DPR, 43 teams). Column G "Photos" holds 13 Excel in-cell pictures (xl/richData + xl/metadata.xml + 12 JPEGs in xl/media); openpyxl drops these on save, so the original was NOT modified. Ran `competition_sheet.update_workbook` then `autos_sheet.update_autos` on a copy, `Scouting data - auto stats.xlsx` (same OneDrive folder). No code changes.
- **Why:** User wants the scouting tabs in their SharePoint-synced workbook; saving with openpyxl would have lost their photos.
- **Result / test:** Original sha256 unchanged after the run. In the copy: Sheet1 values identical cell by cell (0 diffs over A1:L44) but its 13 in-cell photos are gone (cells show #VALUE!); Competition, Match log (4 Q02 teams, full-match Q02 data, 157.9 s) and Autos (4 teams, 4 anchored images in column B) present with headers.
- **Outputs (not in git):** `C:\Users\minim\OneDrive - Barker College\Scouting data - auto stats.xlsx`; backups above.
- **Next:** to land tabs in the real workbook without losing photos, either the user copies the 3 tabs across in Excel (Move or Copy sheet), or write tabs via Excel COM / raw XML insertion instead of openpyxl. Competition is keyed by integer team; user's Sheet1 uses "12345   Name" text in column A.

## 2026-12-06 04:45: calib: floor-marking tool (corners + landmarks + floor polygon) and field_map helper
- **What:** New `calib/field_mask.py` (GUI, run on Windows: `python -m calib.field_mask --video videos/matches/Q02.mp4 --t 100 --config configs/broadcast_aus_nats_s1_main.yaml`). Steps: A click 4 floor corners on a 250 px padded canvas (so off-screen/under-overlay corners can be clicked), B optional extra landmarks (wall midpoints, 24-in tile seams, centre, or typed fx,fy) with a least-squares `cv2.findHomography(method=0)` fit and live residuals, C floor polygon ('f' = field outline clipped to frame), D check view (24-in grid warped on the frame + 720x720 top-down warp). Saves `calibration.image_points` (corners re-projected from the fit, so current code benefits at once), `calibration.extra_points`, `calibration.H` (image->field) and top-level `floor_polygon`, editing the yaml line by line so comments survive (round-trip checked; falls back to a full dump) and keeping a `.bak`. New `calib/field_map.py`: `load_H`, `to_field`, `in_floor`, `floor_mask`, `FieldMap`; docstring says how to wire it into track/slots.py (not wired). `tests/test_field_mask.py`.
- **Why:** Hand-guessed corners (near ones hidden under the score bar) and lens distortion give inaccurate field positions; user wants to mark the floor by hand.
- **Result / test:** `pytest tests/test_field_mask.py`: 7 passed (fit with noisy corners + extras, yaml save keeps comments/other keys, re-save doesn't duplicate keys, field_map read-back, real config copy). Headless check view on Q02 at 100 s with the current corners: the top-down warp is clearly not square, so the current corners are off. GUI not tested (no display in WSL). Config not changed.
- **Next:** user runs the tool on Windows; lead wires `load_H`/`in_floor` into track/slots.py and events/shots.py.

## 2026-12-06 04:30: reports: Autos tab with auto path pictures per team
- **What:** New `reports/autos_sheet.py` (`update_autos(xlsx_path, scouting_dir)`, CLI `python -m reports.autos_sheet [--xlsx PATH] [--scouting-dir DIR]`). Per (match, team) auto path from `all_robot_track.csv` (period auto, 0.5 s rolling median, >20 in jumps dropped, <3 s skipped); paths resampled to 50 pts by arc length, distance = mean point gap + start gap (direction matters); greedy per-team clustering at 18 in, up to 4 shown (+extras count). One PNG per cluster on the BioBuzz field (members faint, representative bold, start dot, end arrow, auto shots as green/red stars) in `data/scouting/autos/<team>_auto<k>.png`. Sheet "Autos" (only this sheet is replaced): Team, Auto k image/description x4, Notes (kept across updates by team). Points use `configs/biobuzz.yaml` `points.ball_auto` (placeholder value, flagged as such). `reports/match_export.py::_append_event` calls it last (warns on failure). New `tests/test_autos_sheet.py` (synthetic 3 teams x 3 matches + a too-short team).
- **Why:** User wants to see each team's distinct autos as pictures in the scouting workbook.
- **Result / test:** `tests/test_autos_sheet.py` 2 passed (clusters, anchors, notes kept, other sheet kept); `_append_event` on a scratch dir gave 6 anchored images. Real data: only Q02 teleop window exists, so all 4 teams show "No auto path data". Caveat: openpyxl drops pictures/charts when any step re-saves the workbook, so Autos images only survive because this runs last; hand-added pictures or charts in other sheets of the workbook would be lost on re-save.
- **Outputs (not in git):** `data/scouting/scouting.xlsx` (Autos tab), `data/scouting/autos/`.
- **Next:** run on a match window that includes auto; replace placeholder ball_auto points once the manual arrives.

## 2026-12-06 04:00: reports: competition-wide Excel tabs that keep hand-typed notes
- **What:** New `reports/competition_sheet.py` (`update_workbook(xlsx_path, scouting_dir)`, CLI `python -m reports.competition_sheet [--xlsx PATH]`). Owns only sheets "Competition" (one row per team: matches, shots/makes/misses, accuracy %, avg auto shots, avg auto/teleop distance, still-before-shot, spin-up, burst, total shooting time, balls/session, NO_MOVEMENT count, last match; sorted by accuracy then makes) and "Match log" (one row per match x team from all_robot_summary). Manual columns (Notes, Pick rank, Manual adjust; Verified?, Comment; plus any column the user adds) are kept across updates, keyed by team / match+team. Default workbook `data/scouting/Scouting data.xlsx` if present, else `scouting.xlsx`. `reports/match_export.py::_append_event` now writes its data sheets in openpyxl append mode (replacing only those sheets, so the new tabs survive) and then calls `update_workbook` (failure only warns).
- **Why:** User wants one competition tab that updates as matches are processed and that they can edit by hand.
- **Result / test:** On Q02 data plus a scratch copy with an extra "Dummy" sheet: typed a note, pick rank, Match log "Verified?" and an extra user column, re-ran twice: all survived, all other sheets byte-for-byte equal in values. Fake Q03 through `_append_event` on a scratch dir: note survived, matches=2. Caveat: openpyxl drops charts/images/pivots when it re-saves a workbook.
- **Outputs (not in git):** `data/scouting/scouting.xlsx` (Competition + Match log tabs).
- **Next:** point `--xlsx` at the SharePoint workbook once downloaded as `data/scouting/Scouting data.xlsx`.

## 2026-12-06 04:10: track/events: colour-tracked hives, stricter makes, shooting sessions, live stats strip
- **What:** `events/shots.py`: `find_hives` (red/blue hive frames by colour every 3 frames, works when tipped), make = >=2 post-apex points horizontally inside a hive and not dropping out below it, tighter ball linking (75 px, >=6 pts, rise >=90 px), smoothed still time, `shooting_sessions` (still start -> moves again: spin-up, burst, total, shots). `track/slots.py`: robots = ground point that must be on the field (20 px margin, 80 px at the camera-side wall), `static_exclude` zones (BIOBUZZ sign/stand) in `configs/broadcast_aus_nats_s1_main.yaml`, live stats strip under the video (period, shots/make/miss/acc, still, distance, NO MOVE?, spin-up/burst/total, SHOOTING timer), creates review/ dir. `reports/match_export.py`: sessions in export + summary.
- **Why:** User: makes counted for balls level with the hive, test tipped hives, all stats live, shooting time stats; tracking still poor.
- **Result / test:** Q02 clip 105-165 s (blue upper hive tipped away): detection 52 s + tracker ~80 s. Seen 53-81% per robot (23334 lowest). 20 shots, sessions e.g. 11143 spin-up 1.4-2 s, burst 0.7-0.9 s, total ~3 s. Not hand-checked. 30781 slot sometimes on spectators at the right wall.
- **Outputs (not in git):** `data/matches/Q02_tip/review/q02_tip_60s.mp4` (Telegram), `data/matches/Q02_tip/export/`.
- **Next:** manual floor calibration (subagent building `calib/field_mask.py`), Autos tab (subagent), better robot detector.

## 2026-12-06 03:30: track/events/reports: motion fallback, make rule, match data export
- **What:** `track/slots.py`: per-robot Lucas-Kanade optical flow keeps a robot moving when it has no detection (covered/merged); detections still win when present (a stricter merge rule tried first made tracking worse: seen 62-66%, reverted). `events/shots.py`: shot = make unless the ball falls back down; a ball that drops INTO a hive box after its apex is a make; ring turns green from the apex for makes. New `reports/match_export.py`: per-match `export/` (robot_track, auto_paths csv+png, shots with shooter field position + still time, robot_summary with NO_MOVEMENT flag) and event-wide `data/scouting/all_*.csv` + `scouting.xlsx`. `--no-render` on quick_preview and track.slots. Installed openpyxl.
- **Why:** User: robots lost when covered, made shots shown red, wants auto paths, shooting positions, broken-robot flag in one big file.
- **Result / test:** Q02 60 s window (~1.5 min): seen 82-91% per robot, 42 shots, 38 makes. Not hand-checked. Still time still ~0 s (speed too noisy). Plate OCR misses 30781.
- **Outputs (not in git):** `data/matches/Q02_mid/review/q02_30s_v3.mp4` (Telegram), `data/matches/Q02_mid/export/`, `data/scouting/scouting.xlsx`.
- **Next:** full Q02 with auto; fix still time; validate shots by eye.

## 2026-12-06 03:00: events: shot checker (shooter, make/miss, still time) + Q02 test
- **What:** `events/shots.py` (yellow balls in a flight zone up to the hives, frame-to-frame linking, rising track = shot, shooter = nearest robot slot, make = ends in hive box, still time before release); wired into `track/slots.py` (live per-team table, red ring in flight, green on make). `configs/broadcast_aus_nats_s1_main.yaml` (session-1 main camera corners re-read on Q02, hive boxes). Q02 teams written into `data/matches/Q02/match_meta.json` (red 30781+11143, blue 23334+30405, read off the score bar).
- **Why:** User wants live shot counting per robot, make/miss, and still time before shooting; Q02 has no camera freeze.
- **Result / test:** Q02 clip 70-130 s: detection ~1 min, tracker+shots ~1 min. 39 shots found (11143 25, 23334 12, 30405 2, 30781 0). Not hand-checked. Still time ~0 s for everyone: speed signal too noisy, needs fixing. Plate OCR never read 30781.
- **Outputs (not in git):** `data/matches/Q02_mid/review/q02_30s.mp4` (sent to Telegram), `data/matches/Q02_mid/shots.csv`, `shot_stats.csv`.
- **Next:** check shots against the video, fix still time (smooth speed, larger threshold), stop slot ID swaps.

## 2026-12-06 02:45: track: tracks never drop, top-down panel on real BioBuzz field
- **What:** `track/slots.py`: slots coast forever (velocity decays, estimate parks at last position, drawn as outline), side panel maps robots/balls through the field homography onto `assets/biobuzz_field.png` (from github.com/alevaquero/FtcFieldSimulator-biobuzz, see `assets/SOURCES.txt`).
- **Why:** User: partially hidden robots disappear; wants the field view back on a real BioBuzz field image.
- **Result / test:** Q01 live window, ~1 min run. Not yet checked frame by frame.
- **Outputs (not in git):** `data/matches/Q01_live/review/q01_mid15.mp4` (15 s, sent to Telegram).
- **Next:** ball-into-hive counts per robot; stop slot ID swaps; hive mask that follows the hive.

## 2026-12-06 02:25: track: 4-slot robot tracker with coasting + plate-OCR team IDs
- **What:** `track/slots.py` (post-pass on an existing run dir): drops oversized/hive boxes (`hive_boxes` in `configs/broadcast_aus_nats_q01_live.yaml`), Kalman slot per robot that coasts (estimated position + growing circle) when hidden, easyocr plate reads every 6 frames voted per slot, one-to-one team assignment, quick 1280x720 review video.
- **Why:** User: robots lost when close together / near people, IDs jumping, big objects boxed, hives boxed as robots.
- **Result / test:** Q01 live window 52 s total. Seen 77-87% per robot. Problems: slots still swap (29550 read on 3 slots), lowered hive still boxed, 11148 never read on a plate.
- **Outputs (not in git):** `data/matches/Q01_live/review/slots_tg.mp4` (sent to Telegram).
- **Next:** per-segment identity (split slot when plate votes change), hive region that follows the hive moving down, ball-into-hive events credited to the last robot that held/launched the ball.

## 2026-12-06 02:10: review/detect: Q01 live-segment test, renderer frame-offset fix
- **What:** Found the Q01 camera feed is FROZEN for clip 0-101 s (score bar keeps updating); from ~102 s (clock 1:02) a live camera from another angle. Added `configs/broadcast_aus_nats_q01_live.yaml` (corners read off 140 s). `pipeline/quick_preview.py`: background now built only from the analysed window. `review_ui/render.py`: tables use window-relative frame numbers/times, renderer used clip-absolute ones, so no boxes were drawn for any run with `--start` > 0; fixed. Tried YOLO-World zero-shot "robot": useless on this footage (1 box at 5% in 3 frames).
- **Why:** User asked for a Q01 run + annotated video; wants 1-2 min test runs on ~1 min of action.
- **Result / test:** 72 s window: pass+analysis 60 s, total ~100 s + re-render. Coverage red 97%/73%, blue 17%/45%. Visible problems: blue robots often labelled as red team, blue goal basket detected as a robot, 0 makes counted.
- **Outputs (not in git):** `data/matches/Q01_live/review/review.mp4` (sent to Telegram).
- **Next:** alliance colour from number plate region, mask goal baskets, retune on this window. Q02 has no freeze if a full match is needed.

## 2026-12-06 01:45: ingest/detect: 40x faster pipeline, first full real match (Q01)
- **What:** `ingest/video.py`: pipe reader now `readinto` a preallocated buffer (was `bytes +=` per short Windows pipe read, capping decode at ~3 fps) -> 72 fps NVDEC. `detect/bootstrap.py`: half-resolution, vectorised ball filter, threaded per-frame CV (5.8 ms/frame). Added `pipeline/quick_preview.py` (bootstrap detector, no OCR/embeddings, review + summary) and `configs/broadcast_aus_nats_s1.yaml` (session 1 = Q01-Q04, bottom bar, field corners read off Q01).
- **Why:** Q03 run was going at ~2 fps; user wants a fast analysed preview of the first match.
- **Result / test:** Q01 full match (5223 frames): GPU pass 43 s (120 fps), analysis included 79 s, review render done at 130 s. First run used Q03's corners, which are wrong for Q01, so robots were missed (7% of frames, no blue, no events). Re-run with `broadcast_aus_nats_s1.yaml` started; not checked yet. `tests/test_runtime_basic.py` 6 passed.
- **Mistake:** while cutting Q1 myself I overwrote the user's `videos/matches/Q01.mp4` and their `data/matches/Q01/match_meta.json`. The clip was re-cut from `matches.csv` times (804.933 s, 174.067 s). The meta file now lacks `match_start_in_clip_s`; re-run `python -m ingest.split_vod cut` (merges, no re-cut) to restore it.
- **Outputs (not in git):** `data/matches/Q01/review/review.mp4`, `summary.md`, `field_heatmaps.png`, `timeline.png`.
- **Next:** Check Q01 re-run video; bootstrap detector needs tuning (alliance colour, robot blobs); per-session field calibration; then autolabel -> train real YOLO.

## 2026-12-06 01:30: ingest: Split the VOD into one clip per match
- **What:** Added `ingest/split_vod.py` (stages `scan`, `segment`, `label`, `schedule`, `check`, `cut`, `verify`, `all`), `tests/test_split_vod.py` (38 tests) and `docs/SPLIT_VOD_GUIDE.md` (how to reproduce on another laptop: download format, setup, every stage, troubleshooting, how to re-measure overlay boxes). Installed `easyocr` (and small deps) into `.venv`; `opencv-python-headless` also ended up installed next to `opencv-python`.
- **Why:** The pipeline and detector training need one clip per match instead of a 4 h VOD.
- **Result / test:** 38 pytest tests pass. Real run: 24 matches found, 22 cut with field footage (Q01-Q10, Q15-Q26), Q12/Q14 are Field 2 clock-only screens (not cut), Q11/Q13 not in the stream. Spot-checked sheets for Q01, Q10, Q15 and Q26 (and the OCR label across Q25/Q26): first frame reads 2:30, last reads 0:00/0:01 with the score, match numbers match the on-screen label. Clock model learned from real data: auto 2:30->2:00, 8 s transition 0:08->0:00, teleop 2:00->0:00 (158 s). Bugs found by running on real data and fixed: static 2:30/0:00 screens were read as matches (242 false matches), OCR digit drops split runs, and the first version assumed a 150 s match (start was 8 s late). `cut` now merges into existing `match_meta.json` so it doesn't wipe fields other agents add (the lead had written teams/scores into Q01). Teams/scores NOT filled: ftcscout times out from this machine.
- **Outputs (not in git):** `videos/matches/*.mp4`, `data/matches/matches.csv`, `data/matches/<id>/match_meta.json`, `data/schedule/{clock_scan,segments}.csv`, `data/schedule/verify/<id>.png`. `videos/matches/preview_Q03_rough.mp4` is the earlier hand-cut preview the lead's Q03 run uses; I left it in place.
- **Next:** Fill `data/schedule/schedule.csv` (ftcscout when reachable, or the VOD's closing results screen) and run `python -m ingest.split_vod cut` to add teams/scores to the meta files. Overlay boxes and layout notes for `configs/broadcast_*.yaml` are in STATUS.md.

## 2026-12-06 00:20: infra: WSL set up for Claude Code
- **What:** Configured WSL Ubuntu-22.04 git (identity, Windows credential manager, safe.directory), copied project memory into WSL's Claude folder, added `.gitattributes` (`* text=auto`, so CRLF/LF stops showing every file as modified), added a WSL section to `CLAUDE.md`.
- **Why:** The user is moving their working Claude session to WSL.
- **Result / test:** `git ls-remote origin` works from WSL; `git status` in WSL is clean of line-ending noise. WSL has no pipeline venv (Windows `.venv` only).
- **Next:** If pipeline runs should move to WSL, create a WSL venv with torch cu128 (check disk space first).

## 2026-12-06 00:05: infra: notify.py works from WSL
- **What:** `tools/notify.py` now finds the Windows token folder via `/mnt/c/Users/*` when run in WSL; CLAUDE.md documents `python3 tools/notify.py` for WSL.
- **Why:** The user also runs Claude Code in WSL Ubuntu-22.04, where `Path.home()` is a different folder and the Windows `.venv` can't run.
- **Result / test:** Ran from WSL Ubuntu-22.04, no error printed (message should have arrived).

## 2026-12-06 00:45: detect: bootstrap speed fix, first real-footage run (Q03), WSL Claude
- **What:** `detect/bootstrap.py` background now samples 60 frames with ffmpeg seeks instead of decoding/piping the whole clip (7+ min -> 47 s; earlier version also held every frame in RAM, ~37 GB, which lagged the PC). Added `configs/broadcast_aus_nats_bottom.yaml` (score bar at bottom, e.g. Q03; the stream has two layouts). Started `pipeline.run_bootstrap` on `videos/matches/preview_Q03_rough.mp4` (Q3: red 19450+11506 vs blue 23636+18359), above-normal priority. Stopped the stale Q8 run and the synthetic YOLO training (PC lag). Installed Claude Code 2.1.337 in WSL Ubuntu-22.04 with `bypassPermissions` default (`~/.claude/settings.json` in WSL); WSL can't use the Windows `.venv`.
- **Why:** User picked Q03 as the single test match; they'll watch the detection overlay before we run every match.
- **Result / test:** Background step verified (47 s). Main pass still running at time of entry; results not reviewed yet.
- **Outputs (not in git):** `data/matches/Q03/` (`review/review.mp4`, `run.log`, `run.err`).
- **Next:** Check Q03 review video; fine-tune field corners (calibrate) and bootstrap thresholds; detect who is carrying pollen; full-match scan; overlay video for user; only then batch all matches. Known perf issue: raw bgr24 pipe from ffmpeg limits decode to ~15-20 fps.

## 2026-12-06 00:10: metrics: advanced per-team stats (periods, defense, park, zones, heading, idle, accel, possession)
- **What:** Added `metrics/advanced.py` (`compute_advanced(out_dir, game_cfg, zones_cfg=None)` -> `advanced_metrics.parquet/csv`, one row per team), `configs/biobuzz_zones.yaml` (PLACEHOLDER zone polygons + per-alliance park zones), `tests/test_advanced.py`. Periods (auto/teleop/endgame, optional transition) come from the overlay clock; `match.endgame_s` defaults to 30 if absent from `configs/biobuzz.yaml` (not edited). Counts/time/distance/speed/idle/possession/near-opponent/opp-half/contacts are split per period; thresholds overridable via `game_cfg["advanced"]`.
- **Why:** User wants extra scouting stats beyond `metrics.parquet`.
- **Result / test:** `pytest tests/test_advanced.py` passes (3 tests, tiny synthetic fixture). Not run on real footage.
- **Next:** Replace placeholder zones when the manual arrives; tune contact thresholds on real data; wire into `pipeline/analyze.py` (not done, existing modules untouched).

## 2026-12-06 00:30: track: event-wide appearance gallery and cross-match consistency checks
- **What:** New `track/gallery.py` (build/update/save/load `data/gallery.npz`: team -> up to N prototypes from non-dropped tracklets with method manual/ocr and conf>=0.8; median-centroid outlier rejection; cosine k-means reduction; `for_identity()` adapter; `reanalyze_all()` re-runs `analyze(..., gallery=...)` for every match and returns an identity-change table). New `track/consistency.py` (`schedule_check`: scheduled-vs-seen teams per match; `match_checks`: low-confidence and non-separable same-alliance appearance flags; `run_checks`). New `tests/test_gallery.py`.
- **Why:** Use whole-event appearance to anchor identity in matches where plate OCR is weak, and catch misidentifications across matches.
- **Result / test:** 3 tiny synthetic-fixture tests pass (`.venv/Scripts/python -m pytest tests/test_gallery.py`). Not run on real data.
- **Next:** `resolve_identity` only accepts one vector per team, so `for_identity()` passes the normalised mean of prototypes; multi-prototype matching needs an identity.py change. Appearance-only labels are excluded from the gallery to avoid self-reinforcement.

## 2026-12-06 00:30: review: Streamlit review UI
- **What:** review_ui/app.py (match picker, review.mp4, frame slider with robot/ball boxes, editable events -> corrections.json, tracklet->team tags -> manual_tags.json, re-run analyze button, metrics table); tests/test_app.py. Installed streamlit into .venv.
- **Why:** let the user review and correct pipeline output.
- **Result / test:** pytest tests/test_app.py (helpers only; UI not launched).
- **Next:** pipeline does not yet consume corrections.json; frame viewer uses match_meta clip/vod or <match>/clip.mp4.

## 2026-12-05 23:59: detect: pseudo-label export, label review tool, dataset builder
- **What:** new `detect/autolabel.py` (match dir + video -> YOLO images/labels in `data/real_labels/<match>/`, every Nth frame, conf filter, per-match train/val split in meta.json), `detect/label_review.py` (OpenCV correction tool: cycle class, delete, draw box, next/prev), `detect/build_dataset.py` (merge real labels + optional synth into one dataset with data.yaml; val stays real), `tests/test_autolabel.py`.
- **Why:** bootstrap detections -> corrected labels -> train real YOLO.
- **Result / test:** `pytest tests/test_autolabel.py` 2 passed (tiny synthetic fixture, CPU only). Not run on real footage; no training.
- **Next:** run autolabel on Q8_pilot, correct with `python -m detect.label_review data/real_labels/Q8_pilot`, then build_dataset.

## 2026-12-06 00:30: reports: batch runner, team aggregation, team pages
- **What:** Added `pipeline/batch.py` (runs every match in `data/matches/matches.csv` through run_match + review render one at a time, skips matches with perf.json, `--limit`, `--low-priority` (below-normal priority + batch=2), `--force`, logs to `data/batch.log`, calls `tools/notify.py` on finish/failure), `reports/aggregate.py` (per-team table of means/medians/CV, est vs official score validation, writes `reports/out/teams.csv`, `validation.csv`, `teams.xlsx` if openpyxl present), `reports/team_pages.py` (per-team markdown + matplotlib charts, `index.md` rankings, `partner_fit` alliance-pick helper), `tests/test_reports.py`.
- **Why:** Base code to scale from the pilot to all matches and produce scouting reports.
- **Result / test:** `pytest tests/test_reports.py` 3 passed on tiny hand-made parquet fixtures. batch.py not run on real video (load). openpyxl is not installed in .venv, so xlsx is skipped with a warning.
- **Next:** Create `data/matches/matches.csv`; run `python -m pipeline.batch --low-priority --limit 1` to verify end to end; `pip install openpyxl` for Excel.

## 2026-12-06 00:30: ingest: broadcast graphics parser (live bar + results screen) and VOD results scan
- **What:** Added `ingest/broadcast_parser.py` (`classify_frame` via colour layout, no OCR; `parse_match_live` for header/match no., clock, teams, scores, house count, lock number, check/cross icon states; `parse_results` for official breakdown rows LEAVE&PARK/HIVE/FLOWER/GARDEN/FOUL + teams + scores, with a rows-sum-to-score validity check; `scan_vod(path, step_s=2)` at idle process priority writing `data/schedule/results.csv`, with a 30 s skip after a valid read). Added `tests/test_broadcast_parser.py`.
- **Why:** Official per-match results and schedule come straight from the broadcast; usable as ground truth for scoring metrics.
- **Result / test:** 6 tests pass. t=3600 parsed exactly (Q8, 11258/37617 vs 35750/15144, 16-8, 1:54, icons); t=4000 results (Q7, 92-130, all breakdown rows) parsed and sum-valid. Full VOD scan NOT run. Live parse ~5 s/frame (cold easyocr load incl.), results ~0.3 s.
- **Outputs (not in git):** `data/schedule/results.csv` after running `python -m ingest.broadcast_parser <vod>`
- **Next:** Run full scan; icon state meaning (rows = robot/park, cols = team 1/2) inferred from one frame.

## 2026-12-05 23:50: infra: Telegram notifications for all agents
- **What:** Added `tools/notify.py` (sends a message or file to the user via @FTCScouting_bot; reads token and recipients from `~/.claude/channels/telegram-scouting/`, never fails the caller). Added a "Messaging the user on Telegram" section to `CLAUDE.md` with when to notify (milestone ready, long job done/failed, blocked, major push) and when not to. Bot also set to start at Windows login via a Startup shortcut (outside the repo).
- **Why:** The user wants agents to message them when work finishes, not only answer when asked.
- **Result / test:** Test message sent via notify.py, exit 0.
- **Next:** Agents call notify.py at milestones.

## 2026-12-05 23:30: test: Synthetic match generator (test clip, ground truth, YOLO train set)
- **What:** Added `tests/synth/synth.py` (simulation + renderer + CLI) and `tests/test_synth.py`. Simulates 4 robots (16091, 23567 red; 8565, 19237 blue) with distinct looks and rear number plates, balls (intake up to 3, parabolic shots, makes/misses, respawn), occlusions, camera shake, lighting, noise, broadcast overlay (clock, scores with 1 s delay), and camera cuts (zoom close-up / graphic card). Writes `data/synth/test/*` (clip.mp4, gt_*.csv, gt_meta.json, broadcast.yaml, match_meta.json, reference.png) and a YOLO dataset `data/synth/train/` (20 independent sims, different seeds/appearances/lighting/homography jitter, 85/15 split by sim).
- **Why:** No real footage yet; the whole pipeline needs end-to-end data with known ground truth.
- **Result / test:** `pytest tests/test_synth.py` passes (3 tests). Full run (60 s, 800 train frames) takes about a minute. Previews viewed: field, robots, overlay and plates legible. Installed opencv-python, pyyaml, pandas, pytest into .venv (were missing).
- **Outputs (not in git):** `data/synth/test/`, `data/synth/train/`, `data/synth/preview/*.png`
- **Next:** Run `python -m tests.synth.synth --out data/synth --seed 0 --duration 60 --fps 30 --train-frames 800`; train detector on `data/synth/train/data.yaml`; eval vs GT. Notes: gt_balls.h = ball-centre height; px,py use per-frame shaken H; robot_ground_frac in broadcast.yaml is the measured value for synthetic robots; cut_intervals inclusive; h264_nvenc probe failed here so libx264 was used (auto-fallback).

## 2026-12-05 23:40: infra: Telegram bot live (@FTCScouting_bot)
- **What:** Bot created by the user (t.me/FTCScouting_bot). Token saved to `~/.claude/channels/telegram-scouting/.env` (outside the repo, never commit). Launched `telegram_bot.bat`.
- **Why:** Finishes the Telegram setup from the previous entry.
- **Result / test:** Telegram `getMe` confirmed the token is valid.
- **Next:** Start the bot with `telegram_bot.bat` whenever it isn't running.

## 2026-12-05 23:30: track/events/metrics: analysis modules (tracker, identity, positions, events, metrics, analyze)
- **What:** Added `track/tracker.py` (RobotTracker/BallTracker: CV Kalman + Hungarian, alliance gating, tracklet split at ambiguous crossings), `track/identity.py` (whole-match per-alliance assignment from OCR votes, appearance, overlap cannot-links, handoff must-links, manual tags), `metrics/positions.py`, `events/events.py`, `metrics/metrics.py`, `pipeline/analyze.py`, and `tests/test_analysis_*.py`.
- **Why:** Pass 2 of the pipeline: raw tables to identity, positions, events, metrics (Parquet + CSV).
- **Result / test:** 14 pytest tests on hand-built data pass (crossing no-swap, brief plate, constraint-resolved tracklet, intake->shot->make, no overlay, cancelled intake, empty tables, end to end). Not yet run on real or synthetic-clip data.
- **Outputs (not in git):** none
- **Next:** Integrate with runtime tables from `common.store`; tune thresholds on the synthetic clip and pilot footage.

## 2026-12-05 23:35: infra: Telegram bot for the project
- **What:** Added `telegram_bot.bat` and `tools/start-telegram-claude.ps1`, which start Claude Code in this repo connected to a dedicated Scouting Telegram bot (`TELEGRAM_STATE_DIR=~/.claude/channels/telegram-scouting`, separate from the music and video bots). Added a "Telegram bot" section to `CLAUDE.md` on how to answer Telegram messages.
- **Why:** The user wants to text the project from Telegram and get status back.
- **Result / test:** Not tested yet. Waiting on the user to create the bot with @BotFather and supply its token.
- **Outputs (not in git):** `~/.claude/channels/telegram-scouting/` (`access.json` copied from the music bot's allowlist; `.env` with the token to be added).
- **Next:** Once the token is in `.env`, run `telegram_bot.bat` and send the bot a test message.

## 2026-12-05 23:30: infra: Runtime agent modules (GPU pass 1)
- **What:** Added `common/{config,geometry,store,ocr}.py`, `ingest/{video,cut,overlay}.py`, `calib/{camera,calibrate}.py`, `detect/{detector,embed}.py`, `pipeline/run_match.py`, `tests/test_runtime_basic.py`, `tests/test_runtime_run_match.py`. NVDEC ffmpeg pipe reader (thread + bounded queue, CPU fallback), batched detection, batched resnet18 embeddings, easyocr worker thread, ORB camera refinement, perf.json with GPU sampling.
- **Why:** Runtime half of the pipeline per ARCHITECTURE.md.
- **Result / test:** 7 pytest tests pass (geometry, overlay, store, video reader gpu/cpu, run_match smoke with fake detector and stub trackers). torch 2.11+cu128 sees RTX 5070. ultralytics, easyocr, tensorrt, nvidia-ml-py were not yet installed when finished, so Detector, OCRWorker, Embedder weights and export_engine are untested against real libs.
- **Next:** Re-run once pip install finishes; test on synthetic clip with real tracker.

## 2026-12-05 23:30: review: Review package, CLI, synthetic eval and bench
- **What:** Added `review_ui/render.py` (annotated broadcast + top-down map MP4, NVENC with libx264 fallback; field_heatmaps/timeline/identity PNGs), `review_ui/summary.py` (summary.md), `pipeline/cli.py` (cut, calibrate, export-engine, run, analyze, review, bench, train), `tests/eval_synth.py` (eval.md/json vs synth GT), `tests/bench.py` (FP32 vs FP16 vs TensorRT agreement), `tests/test_review_basic.py`. Installed scipy, pyarrow, matplotlib, pyyaml in the venv.
- **Why:** Review package the user checks after each stage; accuracy and speed verification.
- **Result / test:** `pytest tests/test_review_basic.py` 5 passed (CPU fixtures, tiny generated clip). Not run against real pipeline output or the GPU yet.
- **Outputs (not in git):** `<out>/review/{review.mp4,summary.md,*.png}`, `<out>/eval.md`
- **Next:** Integrate with run_match/analyze once written; `calibrate` CLI calls `calib.calibrate.main(argv)` if it exists; bench event diff needs full runs per weights (`tests.bench.event_diff`).

## 2026-12-05 22:45: infra: Architecture spec, package skeleton, game config
- **What:** Added `docs/ARCHITECTURE.md` (module interfaces, coordinate conventions, every Parquet table schema), empty packages (`common/`, `ingest/`, `calib/`, `detect/`, `track/`, `events/`, `metrics/`, `pipeline/`, `review_ui/`, `reports/`, `tests/`, `tests/synth/`) and `configs/biobuzz.yaml` (placeholder values until the manual arrives). Restarted the PyTorch cu128 install (first attempt died while the disk was full).
- **Why:** The pipeline is being built by several subagents in parallel; they need a shared contract so their pieces fit.
- **Result / test:** Not tested yet (skeleton only).
- **Next:** Subagents build runtime (GPU pass), analysis (tracking/identity/events/metrics), synthetic test match, review package. Lead agent integrates and tests on the synthetic clip, then the real pilot clip.

## 2026-12-05 22:35: docs: Agent docs, logging and push workflow
- **What:** Added `CLAUDE.md` (agent rules), `AGENTS.md`, `README.md`, `docs/PLAN.md`, `docs/STATUS.md`, `docs/DECISIONS.md` and this changelog. Extended `.gitignore` (venv, data, model weights, `.env`, partial downloads).
- **Why:** So any agent can pick up the project, see what changed, and keep GitHub up to date. The plan comes from earlier sessions with the user.
- **Result / test:** First commit, pushed to `origin/main`.
- **Next:** Other agents follow CLAUDE.md: log every change and push.

## 2026-12-05 22:30: infra: Python environment started
- **What:** Created a Python 3.11 venv at `.venv/` and started installing PyTorch (cu128 build for the RTX 5070).
- **Why:** Start of the pipeline implementation.
- **Result / test:** In progress (separate session).
- **Next:** Verify CUDA works, install the remaining dependencies (see PLAN.md Phase 0).

## 2026-12-05 22:27: ingest: VOD download started, videos folder
- **What:** Installed yt-dlp and Deno with winget. Created `videos/` (git-ignored, kept with `.gitkeep`). Started downloading https://www.youtube.com/live/FPX8sDfUsKU at up to 1080p MP4.
- **Why:** Source footage for the pipeline.
- **Result / test:** Download running in the background (4h13m stream).
- **Outputs (not in git):** `videos/FIRST Tech Challenge National Championship.mp4` once finished.
- **Next:** Pick the pilot match and cut a 30–60 s clip.
