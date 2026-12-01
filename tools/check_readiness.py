"""Offline, non-invasive Windows readiness check. No models downloaded."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.config import get_app_settings


def main():
    settings=get_app_settings()
    print('=== YOLO Traffic V47 | KIEM TRA SAN SANG (KHONG TAI MODEL) ===')
    required=['cv2','ultralytics','customtkinter','PIL','easyocr','pyodbc','xlsxwriter','reportlab','torch']
    missing=[name for name in required if importlib.util.find_spec(name) is None]
    for name in required:
        print(('[THIEU] ' if name in missing else '[OK] ')+name)
    torch_spec=importlib.util.find_spec('torch')
    if torch_spec:
        try:
            import torch
            print(f'[GPU] torch={torch.__version__} CUDA={torch.cuda.is_available()}')
            if torch.cuda.is_available():print('[GPU] '+str(torch.cuda.get_device_name(0)))
        except Exception as exc:
            print(f'[GPU] Khong kiem tra duoc: {exc}')
    for key in ('violation_helmet_model','phone_use_model','anpr_local_model'):
        value=settings.get(key)
        if not value:continue
        path=Path(value)
        if not path.is_absolute():path=ROOT/path
        print(f"[MODEL] {key}: {'CO' if path.is_file() else 'THIEU'} | {path}")
    print('[CANH BAO] Model helmet va dien thoai KHONG duoc tao tu dong.')
    print('[CANH BAO] Kiem tra thu vien/model khong thay the test tren video that va SQL Server.')
    if missing:
        print('[HUONG DAN] Chay SETUP_WINDOWS.bat trong thu muc goc de cai dependencies.')
    print('[HUONG DAN] Chay RUN_APP.bat de mo phan mem.')
    return int(bool(missing))

if __name__=='__main__':sys.exit(main())
