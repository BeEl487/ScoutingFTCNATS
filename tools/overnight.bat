@echo off
rem Overnight scouting batch: every match with field footage, then Excel + one Telegram message.
rem Log: data\overnight.log   Per-match output: data\overnight_logs\<id>.log
cd /d "%~dp0.."
set PYTHONPATH=.
start "Scouting overnight" /belownormal /wait .venv\Scripts\python.exe -m pipeline.overnight %*
