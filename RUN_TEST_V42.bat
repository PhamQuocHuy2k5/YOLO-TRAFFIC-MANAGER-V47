@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo [LOI] Chua co .venv. Hay cai dat moi truong va thu lai.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m unittest discover -p "test_v*.py" -q
if errorlevel 1 (
    echo [LOI] Unit test that bai. Khong su dung de bao cao AI accuracy.
    pause
    exit /b 1
)
echo [OK] Unit test logic dat. CAN kiem chung AI tren anh/video that.
.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available())"
pause
