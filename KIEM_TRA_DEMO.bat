@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo [LOI] Chua cai .venv. Chay SETUP_WINDOWS.bat truoc.
 pause
 exit /b 2
)
echo ===== 1. KIEM THU MA NGUON =====
.venv\Scripts\python.exe -m unittest discover -p "test_*.py" -q
if errorlevel 1 (
 echo [LOI] Kiem thu khong dat.
 pause
 exit /b 1
)
echo ===== 2. TRANG THAI MOI TRUONG =====
.venv\Scripts\python.exe tools\check_readiness.py
if errorlevel 1 (
 echo [CANH BAO] Chua day du thu vien de demo.
 pause
 exit /b 1
)
echo [OK] Kiểm tra mã nguồn và thư viện đạt.
echo [LUU Y] Chua chung minh duoc do chinh xac tren video hay ket noi SQL.
pause
