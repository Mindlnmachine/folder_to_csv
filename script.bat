@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if not errorlevel 1 (
    py -m streamlit run "%~dp0streamlit_app.py"
) else (
    python -m streamlit run "%~dp0streamlit_app.py"
)

if errorlevel 1 (
    echo.
    echo Could not start the app. Make sure Python is installed and install dependencies with:
    echo py -m pip install -r requirements.txt
    pause
)
