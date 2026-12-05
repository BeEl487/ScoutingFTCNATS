@echo off
rem Mouse-follow labelling (ground truth for the robot tracker). See tools/follow_label.py.
cd /d %~dp0..
set PYTHONPATH=%~dp0cv2gui;%~dp0..
.venv\Scripts\python tools\follow_label.py
pause
