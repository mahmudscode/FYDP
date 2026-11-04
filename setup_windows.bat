@echo off
rem One-time setup on the Windows training PC. Double-click, or run from a terminal in this folder.
setlocal
cd /d "%~dp0"

echo === 1/4 Checking Python 3.12 and the NVIDIA driver ===
py -3.12 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.12 not found. Install it first:  winget install Python.Python.3.12
  echo Then close and reopen this window and run setup_windows.bat again.
  pause & exit /b 1
)
nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo nvidia-smi not found. Install the latest NVIDIA driver from https://www.nvidia.com/drivers
  pause & exit /b 1
)

echo === 2/4 Creating virtual environment .venv ===
if exist .venv\Scripts\python.exe (
  echo .venv already exists, reusing it.
) else (
  py -3.12 -m venv .venv
  if errorlevel 1 ( echo venv creation failed & pause & exit /b 1 )
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 ( echo pip upgrade failed & pause & exit /b 1 )

echo === 3/4 Installing PyTorch (CUDA 13.0 build; notebook 00 shows the fix if your driver needs the 12.8 build) ===
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
if errorlevel 1 ( echo PyTorch install failed & pause & exit /b 1 )

echo === 4/4 Installing the other packages ===
python -m pip install -r requirements.txt
if errorlevel 1 ( echo package install failed & pause & exit /b 1 )
python -m ipykernel install --user --name fydp --display-name "FYDP (.venv)"

echo.
echo Setup done. Run start_jupyter.bat, then open notebook 00_environment_check first.
pause
