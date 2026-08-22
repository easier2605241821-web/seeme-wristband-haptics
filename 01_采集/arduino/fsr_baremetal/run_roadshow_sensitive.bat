@echo off
chcp 65001 >nul
setlocal
title SeeMe Roadshow Sensitive Demo
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
set "PY=C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "SCRIPT=%HERE%cosmetics_remind.py"

cd /d "%HERE%"

echo ============================================================
echo SeeMe Route B - Roadshow Sensitive Mode
echo ============================================================
echo Current dir: %CD%
echo Python: %PY%
echo Script: %SCRIPT%
echo.

if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  pause
  exit /b 1
)

if not exist "%SCRIPT%" (
  echo [ERROR] Script not found: %SCRIPT%
  pause
  exit /b 1
)

echo [START] Sensitive mode: easier EMG trigger, more demo-friendly but less clean.
echo [PARAM] EMG lo/mid/hi = 1.35 / 1.65 / 2.2
echo [EXIT] Press Ctrl+C while running. The script will send motor OFF.
echo.

"%PY%" "%SCRIPT%" --mode both --baseline-s 3 --lo 1.35 --mid 1.65 --hi 2.2 --min-uv 32 --confirm-ms 120 --release-ms 450 --min-hold-ms 550 --emg-sustain-level 2 --emg-sustain-output 3 --tap-lo 7.0 --tap-mid 9.3 --tap-hi 10.8 --rate-n 6 --emg-gate-ms 600 --haptic-style semantic --light-pulse-ms 150 --pulse-ms 700 --fast-pulse-ms 220 --fast-gap-ms 120 --tap-cooldown-ms 900 --system-ms 500
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
