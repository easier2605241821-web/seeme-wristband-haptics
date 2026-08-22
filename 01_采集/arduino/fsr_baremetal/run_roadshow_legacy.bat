@echo off
chcp 65001 >nul
setlocal
title SeeMe Roadshow Legacy Demo
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
set "PY=C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "SCRIPT=%HERE%cosmetics_remind.py"

cd /d "%HERE%"

echo ============================================================
echo SeeMe Route B - Roadshow Legacy Mode
echo ============================================================
echo Current dir: %CD%
echo Python: %PY%
echo Script: %SCRIPT%
echo.

if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  echo Please check the .workbuddy Python environment.
  pause
  exit /b 1
)

if not exist "%SCRIPT%" (
  echo [ERROR] Script not found: %SCRIPT%
  pause
  exit /b 1
)

echo [START] Legacy vibration style: level + duration, no semantic double-tap patterns.
echo [PARAM] EMG lo/mid/hi = 1.8 / 2.2 / 2.4
echo [PARAM] TAP lo/mid/hi = 7.0 / 9.5 / 11.0
echo [EXIT] Press Ctrl+C while running. The script will send motor OFF.
echo.

"%PY%" "%SCRIPT%" --mode both --baseline-s 3 --lo 1.8 --mid 2.2 --hi 2.4 --tap-lo 7.0 --tap-mid 9.5 --tap-hi 11.0 --emg-gate-ms 600 --haptic-style legacy --pulse-ms 250
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
