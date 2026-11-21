@echo off
rem Copy the FYDP Stage 2 model from this pendrive into LM Studio, start LM Studio and load the model.
rem Windows 10/11. Put this file and fydp-stage2-bn-llama3.1-8b-Q4_K_M.gguf in the same folder, then double-click it.
rem Needs LM Studio installed (https://lmstudio.ai/download); if it is missing, the download page opens.
setlocal
set "FILE=fydp-stage2-bn-llama3.1-8b-Q4_K_M.gguf"
set "SIZE=4920734560"
set "HERE=%~dp0"
set "DEST=%USERPROFILE%\.lmstudio\models\mahmud1419\fydp-stage2-bn"
set "LMS=%USERPROFILE%\.lmstudio\bin\lms.exe"
set "APP="
if exist "%LOCALAPPDATA%\Programs\LM Studio\LM Studio.exe" set "APP=%LOCALAPPDATA%\Programs\LM Studio\LM Studio.exe"
if exist "%LOCALAPPDATA%\Programs\lm-studio\LM Studio.exe" set "APP=%LOCALAPPDATA%\Programs\lm-studio\LM Studio.exe"
if exist "%ProgramFiles%\LM Studio\LM Studio.exe" set "APP=%ProgramFiles%\LM Studio\LM Studio.exe"

echo ==================== 1. Model file ====================
if not exist "%HERE%%FILE%" goto nofile
for %%A in ("%HERE%%FILE%") do set "SRCSIZE=%%~zA"
if not "%SRCSIZE%"=="%SIZE%" goto badfile

echo ==================== 2. LM Studio ====================
if not defined APP if not exist "%LMS%" goto nolmstudio

echo ==================== 3. Copy the model into LM Studio ====================
if not exist "%DEST%" mkdir "%DEST%"
set "DSTSIZE=0"
if exist "%DEST%\%FILE%" for %%A in ("%DEST%\%FILE%") do set "DSTSIZE=%%~zA"
if "%DSTSIZE%"=="%SIZE%" goto copied
echo copying 4.9 GB, this takes a few minutes ...
copy /Y "%HERE%%FILE%" "%DEST%\%FILE%" >nul
if errorlevel 1 goto copyfailed
:copied
echo model is in %DEST%

echo ==================== 4. Start LM Studio and load the model ====================
if defined APP start "" "%APP%"
if not defined APP echo Open LM Studio from the Start menu now.
echo waiting for LM Studio ...
set /a N=0
:wait
if exist "%LMS%" goto loadit
set /a N+=1
if %N% geq 60 goto manual
timeout /t 2 /nobreak >nul
goto wait
:loadit
timeout /t 8 /nobreak >nul
"%LMS%" unload --all >nul 2>&1
"%LMS%" load fydp-stage2-bn -y -c 2048
if errorlevel 1 goto manual
echo.
echo Model loaded. In LM Studio: New Chat (Ctrl+N), ask in Bangla.
goto done

:manual
echo.
echo Could not load it automatically. In LM Studio press Ctrl+L, choose fydp-stage2-bn, click Load.
goto done
:nofile
echo The model file was not found next to this script:
echo   %HERE%%FILE%
goto fail
:badfile
echo The model file on the pendrive has the wrong size (%SRCSIZE% bytes, expected %SIZE%): copy it again.
goto fail
:nolmstudio
echo LM Studio is not installed. The download page opens now.
echo Install it, open it once, close it, then double-click this file again.
start "" https://lmstudio.ai/download
goto fail
:copyfailed
echo Copying failed. Check the free space on drive C: (about 5 GB needed).
goto fail

:done
echo.
echo Chat settings (right panel): temperature 0.2, repeat penalty 1.1, system prompt empty.
echo No graphics card? In the load settings set GPU Offload to 0 and CPU threads to the number of cores.
echo Reminder: about a third of the model's facts were wrong in testing, so check its answers.
pause
exit /b 0
:fail
pause
exit /b 1
