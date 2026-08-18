@echo off
REM ============================================================
REM  Weili wristband -> ForceBand finetune (uses make_split.py splits)
REM  Run AFTER:
REM    1) double-click setup_thinkpad.bat (install forceband-gpu env)
REM    2) run convert_to_forceband.py --all  (produce standard HDF5)
REM    3) run make_split.py                 (produce data\splits_weili\*.txt)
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

if not exist "data\splits_weili\train_weili.txt" (
    echo [ERROR] split not found: data\splits_weili\train_weili.txt
    echo         Run make_split.py first (it generates the split txt files).
    pause
    exit /b 1
)

echo Starting Weili finetune at %DATE% %TIME%
echo This takes roughly 6-12 hours. Do NOT close this window.
echo.

python scripts\finetune.py --train-split data\splits_weili\train_weili.txt --val-split data\splits_weili\val_weili.txt --num-workers 0

echo.
echo ============================================================
echo  Finished at %DATE% %TIME%
echo  Results are in: lightning_logs\emg2force_finetune\
echo ============================================================
pause
