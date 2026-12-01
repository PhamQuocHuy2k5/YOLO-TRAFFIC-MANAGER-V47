@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Chua co .venv. Chay SETUP_WINDOWS.bat truoc.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m benchmark.launcher
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo [LOI] Benchmark chua hoan tat. Khong dung ket qua chua day du.
pause
exit /b %RC%
