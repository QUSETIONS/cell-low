@echo off
setlocal

:: ==========================================
:: Nuclei.io Launcher Script
:: ==========================================

:: 1. Title and Appearance
title Nuclei.io - AI Pathology Workstation
color 0A
cls

echo ===================================================
echo      Nuclei.io - Intelligent Pathology Assistant
echo ===================================================
echo.
echo [INFO] Initializing system...

:: 2. Set Environment Variables
:: Replace this token with your actual key if needed, or rely on system env
set DEEPCELL_ACCESS_TOKEN=your_token_here_if_needed
set PYTHONUTF8=1

:: 3. Check for Virtual Environment
if not exist ".\.venv_311\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at .\.venv_311
    echo Please make sure you are in the correct directory.
    pause
    exit /b 1
)

:: 4. Activate Environment
echo [INFO] Activating Python environment...
call .\.venv_311\Scripts\activate.bat

:: 5. Launch GUI Application
echo [INFO] Starting GUI Application...
echo [INFO] Please wait while SAM2 model loads (approx 10s)...
echo.

:: Run python script. 
:: using 'start /w' waits for it to finish, useful if we want to catch errors after.
:: using 'pythonw' would hide the console, but we want to see logs for now.
python gui_app.py

:: 6. Handle Exit
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Application crashed with exit code %ERRORLEVEL%.
    pause
) else (
    echo.
    echo [INFO] Application closed normally.
)

endlocal
