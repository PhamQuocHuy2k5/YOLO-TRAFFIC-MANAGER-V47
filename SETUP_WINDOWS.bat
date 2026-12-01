@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo YOLO TRAFFIC MANAGER - HP - CAI DAT MOI TRUONG
echo ============================================================

where py >nul 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay Python Launcher ^(py^).
    echo Hay cai Python 3.11 va danh dau Add Python to PATH.
    pause
    exit /b 1
)

if not exist .venv (
    echo Tao moi truong ao Python 3.11...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong tao duoc .venv bang Python 3.11.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if errorlevel 1 (
    echo [LOI] Cai thu vien that bai.
    pause
    exit /b 1
)

echo.
echo [OK] Cai dat thu vien hoan tat.
echo Tiep theo: tao database bang sql\01_create_database.sql trong SSMS.
pause
