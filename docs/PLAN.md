# Plan: FTC Nationals Australia scouting from the stream (BioBuzz)

Agreed with the user on 2026-12-05. If you change the plan, update this file and log it in [../logs/CHANGELOG.md](../logs/CHANGELOG.md).

## Core principles

1. **Raw data layer, then metrics layer.** Save everything the system sees for every frame. Metrics are calculations over the raw data, so a new metric never means re-processing video.
2. **Identity survives occlusion.** Robots keep their team label when plates are out of view.
3. **Test on real footage and show the user**, one milestone at a time.
4. **GPU-accelerated, no accuracy loss.** Every speed-up is A/B checked.

## Raw data saved per frame (Parquet, one folder per match)

- **Robots:** field position, heading (if estimable), speed, bounding box, detection confidence, identity and identity confidence, alliance colour, team number when readable.
- **Balls:** field position, height estimate mid-shot, nearest robot.
- **Possession:** estimated balls held per robot.
- **Overlay:** match clock, period (auto, teleop, endgame), both alliance scores.
- **Camera:** shot type (wide, close-up, replay, graphics), so gaps are known rather than guessed.
- **Appearance:** robot crop plus an embedding, so identity can be re-checked without the video.

## Phases

### Phase 0: Inputs and setup
- Inputs: stream VOD (have it, see STATUS), BioBuzz game manual (**still needed**), match schedule (FTC Events API, needs a free key; or from the user).
- Environment: PyTorch cu128+, Ultralytics YOLO, OpenCV, ByteTrack/BoT-SORT, PaddleOCR or Tesseract, pandas/pyarrow, TensorRT.
- Game model: `configs/biobuzz.yaml` with field dimensions, goals, scoring zones, point values, period timings and the ball limit per robot.

### Phase 1: Ingest and split into matches
- Read the on-screen timer and score overlay every 0.5 s to find match boundaries. Match them to the schedule.
- Cut one clip per match. Tag every frame's camera shot type; only wide shots get full analysis.
- Output: `matches.csv` (match number, teams, alliances, clip path, official score) plus per-frame shot labels.

### Phase 2: Camera-to-field mapping
- Mark field landmarks on a reference frame per camera setup and compute a homography from pixels to field inches.
- Re-align small pans and zooms automatically; flag big changes for a manual re-mark.
- Check: projected tile lines within about 2 in of the real lines.

### Phase 3: Detection model
- Label 400–800 varied frames: red robot, blue robot, ball, goal (plus any other scoring elements from the manual).
- Fine-tune YOLO, holding out 20% for testing. Targets: robots mAP > 0.9, balls > 0.6. Try tiled crops for small balls.

### Phase 4: Tracking and identity
- Track on the field plane and smooth gaps up to about 1 s.
- Identity from alliance colour, the schedule (each robot is one of two teams), plate OCR, appearance embeddings, motion continuity, and a whole-match global assignment pass. Low-confidence stretches get flagged.

### Phase 5: Possession and events
- Rule engine driven by the game config: intake, held-count, shot (start = robot lines up, end = release), make/miss cross-checked against overlay score changes, drops, defensive contact, endgame/park state.
- Every event gets a confidence; low-confidence events go to review.

### Phase 6: Metrics per robot
Cycle time, shot time, intake time, shots/makes/accuracy by period, points contributed (checked against the official alliance score), field heatmap, distance and top speed, defense time, consistency across matches. Missing data from camera cuts is scaled explicitly and flagged, never silently filled.

### Phase 7: Review UI (Streamlit)
Video with overlays, an event timeline with one-click fixes, once-per-match identity confirmation, and corrections fed back into training data.

### Phase 8: Reports
Per-team pages, event-wide rankings, an alliance-pick helper, CSV/Excel export.

### Phase 9: Validation
Estimated alliance points vs official scores (target within 10%), hand counts of 3 matches, and per-metric accuracy reporting.

## GPU plan

| Step | Runs on | Speed-up |
|---|---|---|
| Video decode | NVDEC | Frames stay on the GPU |
| Detection | GPU, TensorRT FP16 | Batches of 8–16 frames |
| Small-ball crops | GPU | Batched with full frames |
| Appearance embeddings | GPU, TensorRT | All crops per frame at once |
| OCR (plates, overlay) | GPU | Crops and score bar only |
| Field mapping | GPU | Bulk |
| Tracking, event rules | CPU, parallel | Cheap |
| Writing data | CPU, background | Never blocks the GPU |

Decode, detect, track and write run as concurrent pipeline stages. INT8 only if it's validated as identical. Every frame is processed for balls. Each milestone reports FPS, GPU utilisation and memory, plus a fast vs full-precision diff.

## Milestones

The user reviews and approves each one before work moves on.

| # | Scope | User reviews |
|---|---|---|
| **M1** | 30–60 s of one match: overlay reading, field mapping, robot detection | Are robot positions on the field map correct? |
| M2 | Same clip: tracking and identity | Does each robot keep the right team label with plates hidden? |
| M3 | Same clip: balls, possession, shots | Are intakes, shots and held counts right? |
| M4 | One full match, all metrics | Do cycle and shot times match? Do estimated points match the official score? |
| M5 | 3–5 matches | Does identity hold across matches? Overall accuracy? |
| M6 | Full event and reports | Final stats and dashboard |

Each milestone's review package: annotated video, top-down replay, CSV tables, a summary with uncertain timestamps, and the speed/GPU report.

## Open questions

- BioBuzz manual: field layout, scoring elements, goals, point values.
- Qualification matches only, or playoffs too?
- Which match and timestamp to use for the pilot clip.
