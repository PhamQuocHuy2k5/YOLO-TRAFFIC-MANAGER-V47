@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [CHUA CAI] Khong thay .venv. Chay SETUP_WINDOWS.bat truoc.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "tools\check_readiness.py"
pause
