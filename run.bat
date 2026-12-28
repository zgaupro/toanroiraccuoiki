@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
start "API" cmd /k .venv\Scripts\python -m uvicorn projectcpm.api.main:app --port 8000
cd frontend
call npm install
call npm run dev -- --open
pause
