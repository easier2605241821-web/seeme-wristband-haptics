@echo off
chcp 65001 >nul
setlocal
title SeeMe Level 2 Reminder
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
set "PY=C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "LAUNCHER=%HERE%run_l2_reminder.py"

cd /d "%HERE%"

echo ============================================================
echo SeeMe Level 2 - Real-time Reminder
echo ============================================================
echo Current dir: %CD%
echo Python: %PY%
echo Launcher: %LAUNCHER%
echo.

if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  pause
  exit /b 1
)

if not exist "%LAUNCHER%" (
  echo [ERROR] Launcher not found: %LAUNCHER%
  pause
  exit /b 1
)

"%PY%" "%LAUNCHER%" %*
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
