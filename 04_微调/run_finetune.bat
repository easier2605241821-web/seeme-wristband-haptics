@echo off
REM ============================================================
REM  ForceBand L3 finetune - RUN (Windows: --num-workers 0 required)
REM  Double-click this file, then leave it running overnight.
REM ============================================================

set CONDA_ACT=
if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set CONDA_ACT=%USERPROFILE%\miniconda3\Scripts\activate.bat
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" set CONDA_ACT=%USERPROFILE%\anaconda3\Scripts\activate.bat
if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" set CONDA_ACT=C:\ProgramData\miniconda3\Scripts\activate.bat

if "%CONDA_ACT%"=="" (
    echo [ERROR] conda not found. Run setup_thinkpad.bat first.
    pause
    exit /b 1
)

call "%CONDA_ACT%"
call conda activate forceband-gpu
if errorlevel 1 (
    echo [ERROR] env forceband-gpu missing. Run setup_thinkpad.bat first.
    pause
    exit /b 1
)

cd /d %~dp0
echo Working directory: %CD%
echo.
echo Starting finetune at %DATE% %TIME%
echo This takes roughly 6-12 hours. Do NOT close this window.
echo.

python scripts\finetune.py --num-workers 0

echo.
echo ============================================================
echo  Finished at %DATE% %TIME%
echo  Results are in: lightning_logs\emg2force_finetune\
echo  Copy that folder back to the desktop machine for L4 eval.
echo ============================================================
pause
