@echo off
chcp 65001 >nul
setlocal
title SeeMe Roadshow Optimized Stable Demo
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
set "PY=C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "SCRIPT=%HERE%cosmetics_remind.py"

cd /d "%HERE%"

echo ============================================================
echo SeeMe Route B - Roadshow Optimized Stable Mode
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

echo [START] 3s resting baseline, then optimized real-time reminder.
echo [PARAM] EMG top3 lo/mid/hi = 2.2 / 2.8 / 3.6, level3 =^> sustained strong
echo [PARAM] EMG min active peak=50uV, valid baseline peak = 12..42uV
echo [PARAM] TAP lo/mid/hi = 12.5 / 15.0 / 17.0, rate-n=7, cooldown=1000ms
echo [GUARD] Motion gate=2.5m/s2, EMG gate after tap=800ms
echo [EXIT] Press Ctrl+C while running. The script will send motor OFF.
echo.

"%PY%" "%SCRIPT%" --mode both --baseline-s 3 --lo 2.2 --mid 2.8 --hi 3.6 --hyst 0.82 --min-uv 50 --emg-score top3 --min-base-uv 12 --max-base-uv 42 --window-frames 16 --smooth-ms 220 --confirm-ms 220 --release-ms 220 --min-hold-ms 350 --emg-sustain-level 3 --emg-sustain-output 3 --emg-motion-gate 2.5 --tap-lo 12.5 --tap-mid 15.0 --tap-hi 17.0 --tap-release 0.45 --rate-window-s 2 --rate-n 7 --emg-gate-ms 800 --haptic-style semantic --light-pulse-ms 100 --pulse-ms 300 --fast-pulse-ms 130 --fast-gap-ms 90 --tap-cooldown-ms 1000 --system-ms 250 %*
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
