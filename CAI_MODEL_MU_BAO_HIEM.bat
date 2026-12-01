@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Khong co .venv. Hay chay BAT_DAU_1_LAN.cmd truoc.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m tools.install_demo_models --install --accept-checkpoint-risk --models helmet
if errorlevel 1 pause
