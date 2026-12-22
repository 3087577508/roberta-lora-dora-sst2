@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" python -m venv .venv
if errorlevel 1 exit /b 1
if not exist .venv\ready (
 "%PY%" -m pip install -r requirements.txt
 if errorlevel 1 exit /b 1
 "%PY%" -m pip check
 if errorlevel 1 exit /b 1
 echo ready>.venv\ready
)
"%PY%" prepare.py
if errorlevel 1 exit /b 1
"%PY%" -u run.py %1
exit /b %errorlevel%
