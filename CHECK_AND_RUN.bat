@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo [THONG BAO] Cai dat lan dau...
 call "%~dp0SETUP_WINDOWS.bat"
 if errorlevel 1 exit /b 1
)
echo [THONG BAO] Kiem tra moi truong...
".venv\Scripts\python.exe" tools\check_readiness.py
if errorlevel 1 (
 echo [LOI] Thieu thu vien - kiem tra loi phia tren.
 pause
 exit /b 1
)
call "%~dp0RUN_APP.bat"
