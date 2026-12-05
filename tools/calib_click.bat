@echo off
rem Field corner/floor marking tool with a window-capable OpenCV (the venv also has opencv-headless).
rem Usage: calib_click.bat [video] [time_s] [config]   (defaults: camera A on Q02)
cd /d %~dp0..
set PYTHONPATH=%~dp0cv2gui;%~dp0..
set V=%~1
set T=%~2
set C=%~3
if "%V%"=="" set V=videos/matches/Q02.mp4
if "%T%"=="" set T=100
if "%C%"=="" set C=configs/broadcast_aus_nats_s1_main.yaml
.venv\Scripts\python -m calib.field_mask --video %V% --t %T% --config %C%
pause
