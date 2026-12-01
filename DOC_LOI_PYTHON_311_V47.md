# HOTFIX: KIEM TRA PYTHON 3.11 TREN WINDOWS POWERSHELL 5.1

## Nguyen nhan

Windows PowerShell 5.1 co the bo dau ngoac kep trong argument `python -c`, bien lenh `print("{}.{}".format(...))` thanh `print({}.{}.format(...))`, gay SyntaxError. Python 3.11 tren may cua ban khong phai nguyen nhan loi nay.

## Da sua

Trong `TU_DONG_KIEM_TRA_VA_CHAY.ps1`, thay lenh kiem tra version bang `import sys; print(sys.version_info.major, sys.version_info.minor, sep=chr(46))` — khong chua dau ngoac kep nen an toan voi PS5.1. Khong xoa `.venv`, khong sua SQL/model.

## Cach chay

Mo PowerShell tai thu muc chua main.py, chay:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\TU_DONG_KIEM_TRA_VA_CHAY.ps1 -TryRecoverModels -InstallVerifiedModels -ReadOnlySqlProbe
```

Luu y: model PT chua tich hop trong ZIP, tai khi cai; chi nap checkpoint tu nguon ban tin cay. Chua co ket qua do do chinh xac tren anh/video thuc te.
