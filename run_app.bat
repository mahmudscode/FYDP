@echo off
rem Start the Bangla CL-CRAG web app. LM Studio must be running with the model loaded (see README.md).
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
cd bangla-cl-crag
python app.py
pause
