@echo off
REM ============================================================
REM  Zero-shot inference env (CPU) - for infer_force.py
REM  This is the LIGHTWEIGHT env for Link-1 only:
REM  quick check whether the pretrained model works on Weili data
REM  (no ground-truth force, no finetune).
REM
REM  PyTorch here is CPU-only (~200MB). If you already ran
REM  04_微调\setup_thinkpad.bat (env: forceband-gpu, CUDA), you
REM  can SKIP this script and just run infer_force.py inside the
REM  forceband-gpu env instead.
REM
REM  Run AFTER installing Miniconda (default install path).
REM ============================================================

set CONDA_ACT=
if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set CONDA_ACT=%USERPROFILE%\miniconda3\Scripts\activate.bat
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" set CONDA_ACT=%USERPROFILE%\anaconda3\Scripts\activate.bat
if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" set CONDA_ACT=C:\ProgramData\miniconda3\Scripts\activate.bat

if "%CONDA_ACT%"=="" (
    echo [ERROR] conda not found. Install Miniconda first:
    echo         https://docs.anaconda.com/miniconda/
    pause
    exit /b 1
)

call "%CONDA_ACT%"

echo [1/3] Creating conda env: forceband-cpu python=3.10 ...
call conda create -n forceband-cpu python=3.10 -y
if errorlevel 1 goto :fail

call conda activate forceband-cpu
if errorlevel 1 goto :fail

echo [2/3] Installing CPU PyTorch - about 200MB, much faster than CUDA ...
pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail

echo [3/3] Installing inference + collection dependencies ...
pip install "timm>=1.0.16" "pytorch-lightning>=2.0" "h5py>=3.0" "numpy>=1.24" "scipy>=1.10" "matplotlib>=3.6" "pyserial>=3.5"
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo  DONE. Inference env ready (CPU).
echo.
echo  To run Link-1 (zero-shot inference):
echo    conda activate forceband-cpu
echo    cd ..\01_采集
echo    python collect_emg_imu.py          (collect data first)
echo    cd ..\03_推理
echo    python infer_force.py --hdf5 ..\01_采集\data\YOUR_FILE.hdf5 --cpu
echo.
echo  Note: infer_force.py needs the emg2force module in 04_微调\
echo        and the checkpoint in 04_微调\checkpoints\. Both are
echo        already in this delivery package.
echo ============================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. Take a photo of this window and send it back.
pause
exit /b 1
