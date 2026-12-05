# Splitting the livestream VOD into one clip per match

For an agent (or person) on a **different laptop** with their own copy of the recording. Follow this top to bottom and you get the same output as the original run: one MP4 per match, labelled `Q01`, `Q02`, …, plus the metadata the pipeline expects.

Code: [../ingest/split_vod.py](../ingest/split_vod.py). Tests: [../tests/test_split_vod.py](../tests/test_split_vod.py).

## 0. What you end up with

```
videos/matches/Q01.mp4 ...             one clip per match (5 s before the clock starts, 10 s after it ends)
data/matches/<id>/match_meta.json      schema in ARCHITECTURE.md (+ match_start_in_clip_s)
data/matches/matches.csv               index of all clips
data/schedule/schedule.csv             match_id, red1, red2, blue1, blue2, red_score, blue_score
data/schedule/clock_scan.csv           raw clock readings (cache, lets you re-run later stages fast)
data/schedule/segments.csv             detected match boundaries + confidence + notes
data/schedule/verify/<id>.png          4-frame check sheets
```

`videos/` and `data/` are git-ignored. **Never commit video.**

## 1. Get the video in the right format

The splitter assumes: **MP4 (H.264 video + AAC audio), 1920x1080, 30 fps**, as one file, in `videos/`.

Source: https://www.youtube.com/live/FPX8sDfUsKU ("FIRST Tech Challenge National Championship", 4h13m). If you already have your own recording, check it with `ffprobe` (below) and re-encode to the format above if needed; the overlay pixel boxes only work at 1920x1080.

One-time installs (Windows, then reopen the terminal so PATH updates):

```powershell
winget install yt-dlp.yt-dlp
winget install Gyan.FFmpeg
winget install DenoLand.Deno      # yt-dlp needs it for YouTube
```

Download (about 4.4 GB, takes a while; keep the quotes around the URL):

```powershell
yt-dlp --no-playlist -P videos -o "%(title)s.%(ext)s" -S "res:1080,ext:mp4:m4a" --merge-output-format mp4 "https://www.youtube.com/live/FPX8sDfUsKU"
```

Result: `videos/FIRST Tech Challenge National Championship.mp4`. If downloads fail, `winget upgrade yt-dlp.yt-dlp` (YouTube changes often).

Check the file:

```bash
ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate -of csv=p=0 "videos/FIRST Tech Challenge National Championship.mp4"
# expect: h264,1920,1080,30/1  and  aac
```

Own recording in another format (different codec/size/fps)? Convert first:

```bash
ffmpeg -i "your_recording.mkv" -vf "scale=1920:1080,fps=30" -c:v libx264 -crf 18 -c:a aac "videos/FIRST Tech Challenge National Championship.mp4"
# with an NVIDIA GPU, faster: -c:v h264_nvenc -cq 18
```

Only a `.part` file in `videos/`? The download is still running. Wait.

Using a different VOD? The match-clock boxes below are specific to this broadcast's graphics. For another stream, re-measure them (section 7).

## 2. Set up Python

```bash
python -m venv .venv                    # Python 3.11
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install numpy pandas opencv-python pytest scipy scikit-image pillow pyyaml python-bidi pyclipper shapely ninja
.venv/Scripts/python -m pip install --no-deps easyocr     # --no-deps: avoids a second OpenCV build
```

- NVIDIA RTX 50-series (Blackwell) needs the **cu128** PyTorch build. Older cards: use whichever CUDA build matches.
- No NVIDIA GPU? Add `--cpu` to every command below. It works but is much slower (the scan can take hours).
- First easyocr run downloads its models (~100 MB). It needs internet once.

Run the tests (no video needed):

```bash
.venv/Scripts/python -m pytest tests/test_split_vod.py -q      # expect 34 passed
```

## 3. Run it

From the repo root:

```bash
.venv/Scripts/python -m ingest.split_vod all --vod "videos/FIRST Tech Challenge National Championship.mp4" --event AUCMP --season 2026
```

Or one stage at a time (each reads the previous stage's CSV, so you can re-run just the later ones):

| Stage | Does | Time |
|---|---|---|
| `scan` | Reads the match clock once per second (ffmpeg NVDEC + easyocr) -> `clock_scan.csv` | ~35 min on an RTX 5070 |
| `segment` | Groups clock readings into matches -> `segments.csv` | seconds |
| `label` | OCRs "Qualification N of 63" for each match -> fills `match_id` | ~1 min |
| `schedule` | Teams and official scores from ftcscout -> `schedule.csv` | seconds |
| `check` | Counts matches, finds gaps/duplicates/low-confidence ones | seconds |
| `cut` | Cuts clips, writes `match_meta.json` and `matches.csv` | ~1 min (stream copy) |
| `verify` | Writes the 4-frame check sheets | ~1 min |

Flags: `--reencode` (cut with `h264_nvenc -cq 18` instead of stream copy, use it if clips start with frozen or black frames), `--force` (overwrite clips), `--cpu`.

## 4. How it works

**Broadcast layout.** The scoreboard graphic is the same everywhere but sits at the **bottom** of the frame early in the stream and at the **top** later (it switched around the 50-minute mark: matches 1-9 bottom, 10 onward top). Both layouts are checked. Pixel boxes at 1920x1080 as `(x, y, w, h)`:

| Item | Bottom layout | Top layout |
|---|---|---|
| Match clock digits | (865, 950, 190, 90) | (865, 125, 190, 90) |
| "Qualification N of 63" label | (1100, 825, 480, 65) | (1100, 0, 480, 65) |

The top layout is the bottom layout shifted up by 825 px. The clock is black digits on a white box; the left side of the bar shows the red alliance (team numbers + score), the right side blue. Other screens: pre-match intro with team names, a results screen ("WINNER", final scores, ranking points), a rankings table (the stream ends on one: "26 / 63 matches played").

**Finding matches.** The clock sequence for one match is: static 2:30 before the start, then **auto 2:30 -> 2:00 (30 s)**, then a **0:08 -> 0:00 transition countdown (8 s)**, then **teleop 2:00 -> 0:00 (120 s)**, then a static 0:00 on the results screen. So a match is **158 s** from the first 2:30 tick to 0:00. During a countdown `vod_time + clock_seconds` is constant, so each countdown is one cluster (`cluster_matches`). Steps: drop static stretches, drop OCR misreads that disagree with their neighbours (the OCR sometimes drops a digit, e.g. "1:9" for 1:29), keep a cluster as a match only if it is a teleop run (2:00 -> 0:00, spans >= 90 s). The end is the teleop run's constant; the start comes from the auto run (2:30 -> 2:00) just before it, or end - 158 s if the auto run was not seen (flagged in `notes`). An auto-to-teleop gap other than 8 s is flagged. Idle screens, replays and cutaways never form a match.

**Field 2 matches (no footage).** Some matches (Q12 and Q14 in this VOD) were played on a second field and the broadcast shows only a **full-screen clock graphic** ("Field 2", clock in a big white box, scores in a top bar) with no robots. These are detected (third layout `field2`, box (520, 400, 880, 440)), listed in `matches.csv` with `clip_path` empty and `NOT CUT`, and no clip is made. Q11 and Q13 do not appear in the stream at all. `scan` only reads `top` and `bottom` by default; to add `field2` without a full rescan: `scan --layouts field2 --start 4600 --end 7300 --append` (widen the range to the gap you want to search, or run it over the whole VOD).

**Cutting.** Clip = `[start - 5 s, end + 10 s]` (about 173 s), stream copy. Stream copy snaps back to the previous keyframe, so the real clip start can be a little earlier than requested. The script looks up that keyframe with ffprobe and records it as `vod_start_s`, so `match_start_in_clip_s` (where the clock first reads 2:30 inside the clip) is correct.

**Teams and scores** come from the public event schedule, not the video. `--event AUCMP` is the FTC event code of the Australia Championship (from the `rc.events/AUCMP` QR code on the rankings screen). If the ftcscout request fails, you can place your own `data/schedule/schedule.csv` (same columns) and re-run `cut`.

## 5. Check the result yourself

```bash
.venv/Scripts/python -m ingest.split_vod check      # numbering gaps, duplicates, low confidence
.venv/Scripts/python -m ingest.split_vod verify     # writes data/schedule/verify/<id>.png
```

Open at least 5 sheets. Each is 4 frames: clip start (robots on the field, before the clock runs), match start (clock about 2:30), match end (clock 0:00 and the score visible), clip end. If the match-start frame shows 2:20 or the match-end frame is not about 0:00, the boundary is off: look at that match in `segments.csv`.

Expected for this VOD: Q1-Q26 were played (the closing rankings screen says 26 of 63). **22 have field footage** (Q01-Q10, Q15-Q26), Q12 and Q14 are Field 2 clock-only, and Q11/Q13 are not in the stream. Anything else is worth investigating.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `scan` very slow | Make sure ffmpeg has CUDA (`ffmpeg -hwaccels` lists `cuda`) and you didn't pass `--cpu`. |
| Match missing from `segments.csv` | Lower `min_readings` in `cluster_matches`, or look at `clock_scan.csv` around that time: is the clock being read (`conf` < 0.5 rows are ignored)? |
| `label unreadable` | Look at the frame at `start_s + 40`; the label box may have moved (section 7). |
| Clips start with frozen/black frames | Re-run `cut --reencode --force`. |
| Wrong match numbers | Labels are OCR'd from 4 frames and majority-voted; see `notes` in `segments.csv`. Fix `match_id` by hand in `segments.csv` and re-run `cut`. |
| ftcscout fails | It returns 403 without a User-Agent (already set in code); if it times out, retry later or provide `schedule.csv` by hand. |
| `UnicodeEncodeError` printing | Set `PYTHONIOENCODING=utf-8`. |

## 7. Re-measuring the boxes for a different broadcast

1. Grab frames: `ffmpeg -ss 1800 -i VIDEO.mp4 -frames:v 1 frame.png` at a few times (during a match, between matches, late in the day).
2. Open them and find the clock box and the match label. Note `x, y, w, h` at 1920x1080.
3. Update `CLOCK_BOX` / `LABEL_BOX` at the top of `ingest/split_vod.py`. If the graphic never moves, set both layouts to the same box.
4. Draw the boxes on a frame (cv2.rectangle) and look at them before running the full scan.
5. Run `pytest tests/test_split_vod.py`.

## 8. Notes for the pipeline (broadcast config)

- Camera: a **fixed wide shot of the field**, angled from one side. The camera position changes a little during the day (different angles between sessions), so calibrate per session rather than assuming one homography. See STATUS.md for the cutaway/replay frequency and the recommended 30-60 s pilot segment.
- Overlay boxes above are what `configs/broadcast_*.yaml` needs under `overlay:` (the clock box). Score boxes were not measured because scores come from the schedule.
