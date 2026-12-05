@echo off
REM Start Claude Code with the Scouting Telegram bot. Keep the window open.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\start-telegram-claude.ps1" %*
