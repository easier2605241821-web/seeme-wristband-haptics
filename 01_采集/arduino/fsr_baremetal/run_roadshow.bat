@echo off
chcp 65001 >nul
setlocal
title SeeMe Roadshow Demo
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
set "PY=C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "SCRIPT=%HERE%cosmetics_remind.py"

cd /d "%HERE%"

echo ============================================================
echo SeeMe Route B - Roadshow Mode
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

echo [START] 3s resting baseline, then real-time reminder.
echo [PARAM] EMG top3 lo/mid/hi = 2.4 / 3.2 / 5.0, only level3 =^> sustained strong
echo [PARAM] EMG valid baseline peak = 12..42uV, min active peak=55uV
echo [PARAM] TAP lo/mid/hi = 12.5 / 15.0 / 17.0, rate-n=8
echo [PATTERN] light=120ms, heavy tap=320ms, fast tap=140+80+140ms, cooldown=900ms
echo [EXIT] Press Ctrl+C while running. The script will send motor OFF.
echo.

"%PY%" "%SCRIPT%" --mode both --baseline-s 3 --lo 2.4 --mid 3.2 --hi 5.0 --min-uv 55 --emg-score top3 --max-base-uv 42 --smooth-ms 180 --confirm-ms 250 --release-ms 150 --min-hold-ms 250 --emg-sustain-level 3 --emg-sustain-output 3 --emg-motion-gate 2.5 --tap-lo 12.5 --tap-mid 15.0 --tap-hi 17.0 --rate-n 8 --emg-gate-ms 700 --haptic-style semantic --light-pulse-ms 120 --pulse-ms 320 --fast-pulse-ms 140 --fast-gap-ms 80 --tap-cooldown-ms 900 --system-ms 300
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
