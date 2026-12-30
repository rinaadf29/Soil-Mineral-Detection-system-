@echo off
REM Convenience launcher for Windows (SoilSense - PDA College of Engineering)
setlocal
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else if exist "%USERPROFILE%\anaconda3\python.exe" (
    set "PY=%USERPROFILE%\anaconda3\python.exe"
) else (
    set "PY=python"
)

echo Using Python: %PY%
echo Starting SoilSense at http://127.0.0.1:5000
echo Press Ctrl+C to stop.
"%PY%" app.py
pause
