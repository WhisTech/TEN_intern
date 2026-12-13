@echo off
REM One-command run (Windows): run.bat   (extra args are passed through)
cd /d "%~dp0"
if not exist .venv ( python -m venv .venv )
.venv\Scripts\pip install --quiet -r requirements.txt
.venv\Scripts\python run.py %*
