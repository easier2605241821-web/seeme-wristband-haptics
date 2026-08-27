@echo off
chcp 65001 >nul
setlocal
title SeeMe Roadshow Optimized Portable
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
set "SCRIPT=%HERE%cosmetics_remind.py"
set "PY="

where py >nul 2>nul
if "%ERRORLEVEL%"=="0" set "PY=py -3"

if not defined PY (
  where python >nul 2>nul
  if "%ERRORLEVEL%"=="0" set "PY=python"
)

if not defined PY (
  echo [ERROR] Python not found.
  echo Run setup_runtime.bat after installing Python 3.10+.
  pause
  exit /b 1
)

if not exist "%SCRIPT%" (
  echo [ERROR] Script not found: %SCRIPT%
  pause
  exit /b 1
)

%PY% -c "import numpy, serial" >nul 2>nul
if not "%ERRORLEVEL%"=="0" (
  echo [ERROR] Missing Python packages: numpy / pyserial
  echo Please run setup_runtime.bat first.
  pause
  exit /b 1
)

cd /d "%HERE%"

echo ============================================================
echo SeeMe Route B - Roadshow Optimized Portable
echo ============================================================
echo Python: %PY%
echo Script: %SCRIPT%
echo Default ports: EMG+IMU=COM4, Nano=COM5
echo To override ports: run_roadshow_optimized_portable.bat --emg-port COM7 --nano-port COM9
echo.

%PY% "%SCRIPT%" --mode both --baseline-s 3 --lo 2.2 --mid 2.8 --hi 3.6 --hyst 0.82 --min-uv 50 --emg-score top3 --min-base-uv 12 --max-base-uv 42 --window-frames 16 --smooth-ms 220 --confirm-ms 220 --release-ms 220 --min-hold-ms 350 --emg-sustain-level 3 --emg-sustain-output 3 --emg-motion-gate 2.5 --tap-lo 12.5 --tap-mid 15.0 --tap-hi 17.0 --tap-release 0.45 --rate-window-s 2 --rate-n 7 --emg-gate-ms 800 --haptic-style semantic --light-pulse-ms 100 --pulse-ms 300 --fast-pulse-ms 130 --fast-gap-ms 90 --tap-cooldown-ms 1000 --system-ms 250 %*
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
