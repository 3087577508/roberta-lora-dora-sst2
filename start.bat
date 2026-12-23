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
set "STAGE=%~1"
if not defined STAGE set "STAGE=smoke"
"%PY%" -u replicate.py --stage "%STAGE%"
exit /b %errorlevel%
