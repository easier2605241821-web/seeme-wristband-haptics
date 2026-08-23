@echo off
chcp 65001 >nul
setlocal
title SeeMe Level 2 Reminder
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "HERE=%~dp0"
for %%I in ("%HERE%..\..\..") do set "ROOT=%%~fI"
set "PY=C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "SCRIPT=%ROOT%\03_推理\l2_realtime_reminder.py"
set "MODEL=%ROOT%\03_推理\models\l2_reminder_s03_s04.json"

cd /d "%HERE%"

echo ============================================================
echo SeeMe Level 2 - Real-time Reminder
echo ============================================================
echo Current dir: %CD%
echo Python: %PY%
echo Script: %SCRIPT%
echo Model: %MODEL%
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

if not exist "%MODEL%" (
  echo [ERROR] Model not found: %MODEL%
  echo Run: cd ..\..\..\02_处理 ^&^& python l2_train_deploy.py --names l2_s03 l2_s04
  pause
  exit /b 1
)

echo [START] 3s resting baseline, then model-based ok/remind prediction.
echo [MODEL] ok = rest/negative/light/normal; remind = heavy/fast
echo [OUTPUT] p(remind)^>=0.55 for 2 windows -^> strong vibration; 1 ok window -^> off
echo [EXIT] Press Ctrl+C while running. The script will send motor OFF.
echo.

"%PY%" "%SCRIPT%" --model "%MODEL%" --emg-port COM4 --nano-port COM5
set "CODE=%ERRORLEVEL%"

echo.
echo [DONE] Exit code: %CODE%
pause
exit /b %CODE%
