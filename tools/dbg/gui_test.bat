@echo off
cd /d %~dp0..\..
set PYTHONPATH=%~dp0..\cv2gui
.venv\Scripts\python -c "import cv2;print(cv2.__file__);cv2.namedWindow('t');cv2.destroyAllWindows();print('gui ok')"
