#!/bin/bash
# Re-track the 4 labelled matches (detections reused) into data/matches/<m>_full, then score vs mouse labels.
cd "$(dirname "$0")/.."
export PYTHONPATH=. WSLENV=PYTHONPATH:SCOUT_OCR_EVERY:SCOUT_NEAR_WALL_PX SCOUT_OCR_EVERY=${SCOUT_OCR_EVERY:-3}
for m in Q02 Q03 Q04 Q05; do
  case $m in Q02|Q04) cfg=configs/broadcast_aus_nats_s1_main.yaml;; Q03) cfg=configs/cam_B.yaml;; Q05) cfg=data/overnight_cfg/Q05.yaml;; esac
  st=$(python3 -c "import json;print(max(0,json.load(open('data/matches/$m/match_meta.json'))['match_start_in_clip_s']-0.5))")
  ( .venv/Scripts/python.exe -m track.slots --video videos/matches/$m.mp4 --run data/matches/${m}_full --broadcast $cfg --start $st --duration 159 --no-render > data/matches/${m}_full/slots_log.txt 2>&1; echo "$m rc=$?" ) &
done; wait
.venv/Scripts/python.exe -m tools.eval_tracking --csv data/labels/eval_${1:-run}.csv | tail -1
