@echo off
REM ============================================================
REM  ForceBand L3 finetune - one-click env setup (RTX A4500)
REM  Run AFTER installing Miniconda (default install path)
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

echo [1/4] Creating conda env: forceband-gpu python=3.10 ...
call conda create -n forceband-gpu python=3.10 -y
if errorlevel 1 goto :fail

call conda activate forceband-gpu
if errorlevel 1 goto :fail

echo [2/4] Installing CUDA PyTorch cu124 - about 2.5GB download, be patient ...
pip install torch --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto :fail

echo [3/4] Installing ForceBand dependencies ...
pip install "timm>=1.0.16" "pytorch-lightning>=2.0" "h5py>=3.0" "numpy>=1.24" "scipy>=1.10" "matplotlib>=3.6" "opencv-python>=4.8" "tqdm>=4.64"
if errorlevel 1 goto :fail

echo [4/4] Verifying GPU detection ...
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('torch:', torch.__version__)"

echo.
echo ============================================================
echo  DONE. If you see "CUDA available: True" and "RTX A4500"
echo  above, everything is ready.
echo  Next step: double-click run_finetune.bat
echo ============================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. Take a photo of this window and send it back.
pause
exit /b 1
