@echo off
rem Opens the field corner/floor marking tool with a window-capable OpenCV (the venv also has opencv-headless).
cd /d %~dp0..
set PYTHONPATH=%~dp0cv2gui;%~dp0..
.venv\Scripts\python -m calib.field_mask --video videos/matches/Q02.mp4 --t 100 --config configs/broadcast_aus_nats_s1_main.yaml
pause
