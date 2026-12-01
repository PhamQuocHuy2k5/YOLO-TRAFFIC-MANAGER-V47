@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0TRAIN_HELMET_3_CLASS.ps1"
pause
