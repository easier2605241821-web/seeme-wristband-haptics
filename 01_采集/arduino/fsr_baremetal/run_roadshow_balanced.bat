@echo off
chcp 65001 >nul
setlocal
title SeeMe Roadshow Balanced Demo
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
set "PY=C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "SCRIPT=%HERE%cosmetics_remind.py"

cd /d "%HERE%"

echo ============================================================
echo SeeMe Route B - Roadshow Balanced Mode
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

echo [START] Balanced mode: based on the 20260826_182334 good field test.
echo [PARAM] EMG lo/mid/hi = 1.6 / 1.8 / 2.4, max-channel score
echo [PARAM] EMG smooth/confirm/release/hold = 150 / 40 / 250 / 300 ms
echo [PARAM] TAP lo/mid/hi = 7.0 / 9.3 / 10.8, rate-n=6, cooldown=900ms
echo [PATTERN] light=150ms, heavy tap=700ms, fast tap=220+120+220ms
echo [EXIT] Press Ctrl+C while running. The script will send motor OFF.
echo.

"%PY%" "%SCRIPT%" --mode both --baseline-s 3 --lo 1.6 --mid 1.8 --hi 2.4 --hyst 0.8 --min-uv 25 --emg-score max --min-base-uv 12 --max-base-uv 60 --window-frames 12 --smooth-ms 150 --confirm-ms 40 --release-ms 250 --min-hold-ms 300 --emg-sustain-level 2 --emg-sustain-output 3 --tap-lo 7.0 --tap-mid 9.3 --tap-hi 10.8 --tap-release 0.5 --pulse-ms 700 --light-pulse-ms 150 --fast-pulse-ms 220 --fast-gap-ms 120 --system-ms 500 --tap-cooldown-ms 900 --rate-window-s 2 --rate-n 6 --emg-gate-ms 600 --emg-motion-gate 0 --haptic-style semantic %*
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
