@echo off
rem Start JupyterLab for training. Keep this window open while a notebook is running.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat ( echo Run setup_windows.bat first. & pause & exit /b 1 )
call .venv\Scripts\activate.bat

rem Keep downloaded models inside the project folder so they travel with it.
set HF_HUB_CACHE=%~dp0.hf_cache\hub
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false

rem Stop Windows from sleeping while training (restored by Windows power settings on next change).
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change monitor-timeout-ac 30

python -m jupyterlab --notebook-dir=notebooks
pause
