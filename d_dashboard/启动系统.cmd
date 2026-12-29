@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Please follow README.md to install Python dependencies first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run code/app.py --server.headless false
if errorlevel 1 pause
