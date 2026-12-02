@echo off
rem One-command setup for Windows.
rem   setup.bat          full project (code + all large files, about 25 GB)
rem   setup.bat app      only what runs the RAG app (about 12 GB)
rem Works inside an already cloned repo, or as a single downloaded file (it clones the repo first).
setlocal
set MODE=%1
if "%MODE%"=="" set MODE=all
set GITHUB_URL=https://github.com/mahmudscode/FYDP.git
if "%FYDP_BRANCH%"=="" (set BRANCH=rag-system) else (set BRANCH=%FYDP_BRANCH%)

if exist "%~dp0bangla-cl-crag" if exist "%~dp0notebooks" (
  set ROOT=%~dp0
) else (
  goto clone
)
goto have_root
:clone
where git >nul 2>nul || (echo git is not installed & exit /b 1)
echo ^>^> cloning %GITHUB_URL% (private repo: log in to GitHub when asked)
git clone --branch %BRANCH% %GITHUB_URL% "%~dp0FYDP" || exit /b 1
set ROOT=%~dp0FYDP\
:have_root
cd /d "%ROOT%"
echo ^>^> project folder: %CD%

where python >nul 2>nul || (echo Python 3.11 or newer is required & exit /b 1)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" || (echo Python 3.11 or newer is required & exit /b 1)
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install huggingface_hub
if "%MODE%"=="app" (
  python -m pip install -r bangla-cl-crag\requirements.txt
) else (
  python -m pip install -r requirements.txt -r bangla-cl-crag\requirements.txt
)
if errorlevel 1 exit /b 1

python scripts\hf_assets.py download %MODE% || exit /b 1

if not exist bangla-cl-crag\.env copy bangla-cl-crag\.env.example bangla-cl-crag\.env

echo.
echo Setup finished.
echo   Start the RAG app:  run_app.bat
echo   Notebooks:          .venv\Scripts\activate  then  jupyter lab notebooks\
echo See README.md for details (LM Studio model import, API keys).
endlocal
