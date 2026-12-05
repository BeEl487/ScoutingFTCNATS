# ScoutingFTCNATS — Architecture & Interface Spec

Goal: extract maximum raw data from FTC Nationals Australia (BioBuzz) broadcast VODs on the
GPU (RTX 5070, Blackwell sm_120, 12 GB), then derive scouting metrics from stored data.
Raw data is never thrown away; metrics are recomputable from Parquet without re-decoding video.

All agents follow [../CLAUDE.md](../CLAUDE.md) (changelog + status + commit/push every change).
Environment: `.venv` (Python 3.11) at repo root. Run with `.venv/Scripts/python`.
Packages: torch/torchvision (cu128), ultralytics, tensorrt-cu12, opencv-python, numpy, pandas,
pyarrow, scipy, pyyaml, easyocr, matplotlib, nvidia-ml-py. ffmpeg on PATH (has
`-hwaccel cuda`, `h264_nvenc`, `h264_cuvid`). Don't install other large packages.

## Coordinate conventions
- **Field coords**: inches. Origin = near-left corner as seen from the broadcast camera.
  `x` 0→144 to the right, `y` 0→144 away from camera. Field is 144 x 144 in.
- **Image coords**: pixels, origin top-left of the full broadcast frame.
- **Homography `H_f2i`** (3x3): field (x,y,1) → image (u,v,w). `H_i2f = inv(H_f2i)`.
- Height above ground for airborne objects: image offset ≈ `h_in * k` px upward, where
  `k = local_ppi(x,y)` = pixel distance between projections of (x,y) and (x+1,y).
- Time: `frame` = integer index within the processed clip (0-based); `t` = seconds from
  clip start = frame / fps. `vod_t` = seconds in the source VOD.

## Code layout
Top-level folders follow CLAUDE.md. Every folder is a Python package (`__init__.py`). Run from
repo root, e.g. `.venv/Scripts/python -m pipeline.cli run ...`. Owner = which build agent writes it.

| Module | Owner | Contents |
|---|---|---|
| `common/config.py` | runtime | `load_yaml(path)->dict`, `deep_merge(a,b)` |
| `common/geometry.py` | runtime | `homography(field_pts, img_pts)`, `project(H, pts Nx2)->Nx2`, `local_ppi(H, x, y)`, `field_polygon_in_image(H, field_w, field_h)` |
| `common/store.py` | runtime | `MatchStore(out_dir)`: `add(table, row)`, `add_many(table, rows)`, `save_npy(name, arr)`, `flush()` -> Parquet; `load_match(out_dir)->dict[str, DataFrame]` (keys = file stems) |
| `common/ocr.py` | runtime | `OCRWorker` thread around easyocr (gpu). `submit(key:dict, img, kind)`; `results()->list[dict]` (key fields + text + conf). kind in {"plate","overlay_clock","overlay_red","overlay_blue"} |
| `ingest/video.py` | runtime | `probe(path)`, `VideoReader(path, start=None, duration=None, gpu=True)` iterating `(frame_idx, t, bgr ndarray)` via ffmpeg NVDEC pipe in a thread; CPU fallback |
| `ingest/cut.py` | runtime | `cut_clip(vod, start_s, dur_s, out_path)` |
| `ingest/overlay.py` | runtime | `parse_clock(text)->seconds|nan`, `parse_score(text)->float|nan` |
| `calib/camera.py` | runtime | `CameraModel(broadcast_cfg, ref_frame)`: `update(frame_idx, bgr)->(H_f2i or None, is_wide, inliers)`. ORB vs reference frame every N frames; wide = refinement OK AND all 4 field corners inside frame |
| `calib/calibrate.py` | runtime | OpenCV click tool: click field landmarks on a frame -> writes `image_points` + reference PNG into a broadcast yaml |
| `detect/detector.py` | runtime | `Detector(weights, imgsz, half, conf, batch)`; `__call__(list[bgr])->list[dict(xyxy Nx4, conf N, cls N)]`; `export_engine(weights, imgsz, batch)` (TensorRT FP16, dynamic batch) |
| `detect/embed.py` | runtime | `Embedder(device, half)`: `__call__(list[bgr crops])->np.ndarray (N,512) L2-normalized` (resnet18 ImageNet, fp16, batched) |
| `track/tracker.py` | analysis | `RobotTracker`, `BallTracker` (Kalman CV + Hungarian) — streaming `update()` called by pipeline per frame; `finalize()` |
| `track/identity.py` | analysis | `resolve_identity(tables, match_meta, gallery=None, manual_tags=None)->DataFrame` |
| `metrics/positions.py` | analysis | `build_positions(tables, identity, fps)->DataFrame` (robot_positions table) |
| `events/events.py` | analysis | `detect_events(tables, identity, positions, game_cfg, fps)->DataFrame` |
| `metrics/metrics.py` | analysis | `compute_metrics(positions, events, game_cfg, fps)->DataFrame` (one row per team) |
| `pipeline/analyze.py` | analysis | `analyze(out_dir, game_cfg, match_meta, manual_tags=None)` — loads Parquet, identity -> positions (+held) -> events -> metrics; writes derived Parquet |
| `pipeline/run_match.py` | runtime | `run_match(video, out_dir, game_cfg, broadcast_cfg, match_meta, weights, opts)->dict perf` — pass 1 (GPU, raw data), then `analyze` |
| `pipeline/cli.py` | review | argparse: `cut`, `calibrate`, `export-engine`, `run`, `analyze`, `review`, `bench` |
| `review_ui/render.py` | review | `render_review(video, out_dir, game_cfg, broadcast_cfg)` side-by-side annotated broadcast + top-down MP4 (h264_nvenc), plots PNG |
| `review_ui/summary.py` | review | `write_summary(out_dir)` -> `summary.md` (metrics, identity, events, uncertain timestamps, perf) |
| `tests/synth/synth.py` | synth | synthetic match generator (test clip + ground truth + YOLO train set) |
| `tests/eval_synth.py` | review | compare pipeline output vs synthetic GT -> `eval.md` + `eval.json` |
| `tests/bench.py` | review | A/B: PyTorch FP32 vs TensorRT FP16 — speed and output agreement |
| `tests/test_*.py` | each | pytest unit tests for own modules (CPU-only where possible) |

## Streaming tracker interface (called by `pipeline/run_match.py` every frame)
```python
rt = RobotTracker(fps, gate_in=30.0, max_gap_s=1.0, ambig_in=22.0)
# dets: wide frames only, robots with field coords; on non-wide frames call rt.update(frame, [])
res = rt.update(frame:int, dets:list[dict(det_id:int, alliance:str, fx:float, fy:float, conf:float)])
#   -> dict[det_id] = dict(tracklet, kf_fx, kf_fy, kf_vx, kf_vy)
rows = rt.finalize()          # -> list of tracklets.parquet rows

bt = BallTracker(fps, gate_px=90.0, max_gap=4)
res = bt.update(frame:int, dets:list[dict(det_id:int, cx:float, cy:float, conf:float)])
#   -> dict[det_id] = dict(track, kf_cx, kf_cy, kf_vx, kf_vy)
bt.finalize()                 # -> list[dict(track, start_frame, end_frame, n_dets)] (not stored)
```
Sampling defaults in pass 1: embeddings every 3rd frame per robot detection; plate OCR every
5th frame per robot detection; overlay OCR every 15 frames; crops every 15 frames per tracklet.

## Configs
`configs/biobuzz.yaml` (game; PLACEHOLDER until manual arrives):
```yaml
name: BioBuzz
field: {width_in: 144, height_in: 144}
match: {auto_s: 30, transition_s: 0, teleop_s: 120}   # total clock 150 s
classes: [robot_red, robot_blue, ball]                 # YOLO class order
max_balls_held: 3
goals:                                                 # field coords + height of opening
  red:  {x: 132, y: 132, height_in: 38, radius_px_per_ppi: 9}
  blue: {x: 12,  y: 132, height_in: 38, radius_px_per_ppi: 9}
points: {ball_auto: 2, ball_teleop: 1}
events:
  intake_margin_px: 25        # ball track death within robot bbox expanded by this -> intake
  launch_margin_px: 25
  launch_speed_px_s: 250      # min initial ball speed for a shot
  robot_stop_speed_in_s: 8    # robot considered stopped/aimed below this
  volley_gap_s: 1.5
  occlusion_cancel_s: 1.5
```
`configs/broadcast_<name>.yaml` (per VOD/camera):
```yaml
calibration:
  field_points: [[0,0],[144,0],[144,144],[0,144]]
  image_points: [[260,1030],[1660,1030],[1370,300],[550,300]]
  reference_frame: null        # path to PNG of a clean wide shot (for ORB refinement)
overlay:                       # pixel boxes [x,y,w,h] in the full frame
  clock: [880,10,160,50]
  red_score: [700,10,120,50]
  blue_score: [1100,10,120,50]
robot_ground_frac: 0.5         # ground point y = y1 + frac*(y2-y1); real robots ~0.8
```
`match_meta.json` (per match):
```json
{"match_id": "Q12", "vod": "path/or/url", "vod_start_s": 0.0,
 "teams": {"red": [16091, 23567], "blue": [8565, 19237]}}
```

## Raw data tables (Parquet, in `data/matches/<match_id>/`) — written by pass 1
`frames.parquet`: frame:int, t:float, vod_t:float, is_wide:bool, cam_inliers:int,
  H_f2i: list[float] (9, row-major; null if not wide), decode_ms, detect_ms.

`robot_dets.parquet` (every robot detection, wide frames only get field coords):
  frame, det_id:int (unique in match), alliance:str ("red"/"blue"), conf,
  x1,y1,x2,y2 (px), gx,gy (ground point px), fx,fy (field in; NaN if not wide),
  tracklet:int (-1 if unassigned), kf_fx,kf_fy,kf_vx,kf_vy (Kalman-filtered field pos/vel, in & in/s).

`ball_dets.parquet`: frame, det_id, conf, x1,y1,x2,y2, cx,cy (px), fx,fy (field, assuming
  on ground; NaN if not wide), track:int (-1 if none), kf_cx,kf_cy,kf_vx,kf_vy (px, px/s).

`embeddings.npy` (float16, N x 512) + `embeddings_index.parquet`: row:int, frame, det_id, tracklet.

`ocr.parquet`: frame, kind, det_id (-1 for overlay), tracklet, text:str, conf:float.

`overlay.parquet` (parsed, ~2 Hz): frame, t, clock_s:float (seconds remaining, NaN if unreadable),
  red_score:float, blue_score:float.

`tracklets.parquet` (from RobotTracker.finalize()): tracklet, alliance, start_frame, end_frame,
  n_dets, split_from: list[int] (tracklets it was split from because of an ambiguous crossing).

`crops/` JPEGs: `crops/<tracklet>_<frame>.jpg` every 15 frames per tracklet.

`perf.json`: per-stage ms, fps, GPU util/memory samples, precision mode, model path.

## Derived tables — written by analysis (pass 2, recomputable)
`identity.parquet`: tracklet, alliance, team:int (or -1 unknown), conf:float 0..1,
  method: str ("manual"|"ocr"|"appearance"|"constraint"|"unanchored"), dropped:bool,
  ocr_votes:int, app_margin:float.

`robot_positions.parquet`: frame, t, team, alliance, fx, fy, vx, vy, speed, observed:bool
  (interpolated rows for gaps ≤ 1 s have observed=False), id_conf, held:int.

`events.parquet`: event_id, frame, t, type ∈ {"intake","shot","make","miss","volley",
  "intake_cancelled"}, team, alliance, ball_track, fx, fy, value (e.g. shot duration s,
  points), conf, related_event (e.g. make→shot id).
  - `shot` rows: value = shot duration s (robot stop/aim → release); extra columns
    `stop_frame`, `volley_id`.

`metrics.parquet` (one row per team): team, alliance, frames_observed, coverage_frac,
  intakes, shots, makes, misses, accuracy, est_points, cycle_time_med_s, cycle_time_mean_s,
  shot_duration_med_s, intake_to_shot_med_s, volleys, distance_in, max_speed_in_s,
  mean_speed_in_s, id_conf_mean.

## YOLO class order
0 robot_red, 1 robot_blue, 2 ball. Weights at `models/scout_det.pt` / `models/scout_det.engine`.

## Synthetic test assets (`data/synth/`)
`data/synth/test/clip.mp4`, `gt_robots.csv` (frame,team,alliance,x,y,theta,held,plate_visible,
px,py), `gt_balls.csv` (frame,ball_id,x,y,h,px,py,state ∈ ground|held|air|scored),
`gt_events.csv` (frame,t,type ∈ intake|shot|make|miss,team,ball_id),
`gt_meta.json` (fps, width, height, teams, cut_intervals [[f0,f1],...], H_f2i),
`broadcast.yaml`, `match_meta.json`.
`data/synth/train/` YOLO dataset (`images/{train,val}`, `labels/{train,val}`, `data.yaml`).
