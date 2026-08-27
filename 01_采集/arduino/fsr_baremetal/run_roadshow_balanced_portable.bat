@echo off
chcp 65001 >nul
setlocal
title SeeMe Roadshow Balanced Portable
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
echo SeeMe Route B - Roadshow Balanced Portable
echo ============================================================
echo Python: %PY%
echo Script: %SCRIPT%
echo Default ports: EMG+IMU=COM4, Nano=COM5
echo To override ports: run_roadshow_balanced_portable.bat --emg-port COM7 --nano-port COM9
echo.

%PY% "%SCRIPT%" --mode both --baseline-s 3 --lo 1.6 --mid 1.8 --hi 2.4 --hyst 0.8 --min-uv 25 --emg-score max --min-base-uv 12 --max-base-uv 60 --window-frames 12 --smooth-ms 150 --confirm-ms 40 --release-ms 250 --min-hold-ms 300 --emg-sustain-level 2 --emg-sustain-output 3 --tap-lo 7.0 --tap-mid 9.3 --tap-hi 10.8 --tap-release 0.5 --pulse-ms 700 --light-pulse-ms 150 --fast-pulse-ms 220 --fast-gap-ms 120 --system-ms 500 --tap-cooldown-ms 900 --rate-window-s 2 --rate-n 6 --emg-gate-ms 600 --emg-motion-gate 0 --haptic-style semantic %*
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
