@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0TU_DONG_KIEM_TRA_VA_CHAY.ps1" -TryRecoverModels -InstallVerifiedModels -ReadOnlySqlProbe
if errorlevel 1 (
  echo.
  echo Loi cai dat / chay chuong trinh. Xem thong bao o tren.
  pause
)
