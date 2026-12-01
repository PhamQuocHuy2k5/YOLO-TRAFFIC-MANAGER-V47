@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo ===== CAI MODEL DIEN THOAI THU NGHIEM =====
echo Model: jashwanthpeddisetty0712/violation-detection-yolov8
 echo WARNING: The publisher does not declare a redistribution license.
echo The model has NOT been validated for Vietnamese motorcycles.
echo It is for local academic evaluation, not enforcement.
echo Loading third-party PyTorch .pt checkpoints carries security risk.
echo Model weights will not be included in distributed project zip.
echo.
choice /c YN /n /m "I accept these conditions for local coursework? (Y/N): "
if errorlevel 2 goto cancelled
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0TU_DONG_KIEM_TRA_VA_CHAY.ps1" -TryRecoverModels -InstallVerifiedModels -InstallPhoneDemo -AcceptPhoneUnknownLicense -ReadOnlySqlProbe
if errorlevel 1 (
  echo Error. Review installer logs above.
  pause
)
goto end
:cancelled
echo Cancelled. You can still use BAT_DAU_1_LAN.cmd without phone detection.
:end
