from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path


def check_import(name: str, import_name: str | None = None) -> bool:
    module_name = import_name or name
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", "OK")
        print(f"[OK] {name}: {version}")
        return True
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}")
        return False


print("=" * 72)
print("YOLO TRAFFIC MANAGER V14.0 MODERN UI PRO - KIEM TRA HE THONG")
print("=" * 72)
print("Python:", sys.version.replace("\n", " "))
print("OS:", platform.platform())
print()

checks = [
    check_import("customtkinter"),
    check_import("OpenCV", "cv2"),
    check_import("Pillow", "PIL"),
    check_import("Ultralytics", "ultralytics"),
    check_import("pyodbc"),
    check_import("EasyOCR", "easyocr"),
    check_import("XlsxWriter", "xlsxwriter"),
    check_import("ReportLab", "reportlab"),
]

if all(checks):
    print("\n[OK] Cac thu vien Python chinh da cai.")
else:
    print("\n[FAIL] Thieu thu vien. Chay: python -m pip install -r requirements.txt")

try:
    import torch
    print("\nAI compute:")
    print("  PyTorch:", torch.__version__)
    if torch.cuda.is_available():
        print("[OK] CUDA:", torch.version.cuda)
        print("[OK] GPU:", torch.cuda.get_device_name(0))
    else:
        print("[INFO] CUDA khong kha dung -> ung dung tu dong dung CPU.")
except Exception as exc:
    print("[FAIL] PyTorch/CUDA:", exc)

try:
    import cv2
    print("\nOpenCV DNN Super Resolution:")
    if hasattr(cv2, "dnn_superres"):
        print("[OK] opencv-contrib co module dnn_superres.")
    else:
        print("[INFO] Khong co dnn_superres; ANPR se fallback upscale Lanczos.")
except Exception as exc:
    print("[FAIL] OpenCV SR:", exc)

try:
    import pyodbc
    drivers = pyodbc.drivers()
    print("\nODBC drivers:")
    for driver in drivers:
        print("  -", driver)
    sql_drivers = [d for d in drivers if "SQL Server" in d]
    print("[OK] Co ODBC Driver cho SQL Server." if sql_drivers else "[FAIL] Chua co ODBC Driver cho SQL Server.")
except Exception as exc:
    print("[FAIL] Khong doc duoc ODBC Driver:", exc)

try:
    from app.database import DatabaseManager
    db = DatabaseManager()
    ok, message = db.test_connection()
    print("\nSQL Server:")
    print("[OK]" if ok else "[FAIL]", message)
    db.close()
except Exception as exc:
    print("\n[FAIL] Kiem tra SQL Server:", exc)

try:
    from app.detector import TrafficDetector
    detector = TrafficDetector()
    detector.load_model()
    print("\n[OK] Model YOLO tai/doc thanh cong.")
    print("[INFO] Compute device:", detector.device_label, "| FP16:", detector.use_half)
except Exception as exc:
    print("\n[FAIL] Model YOLO:", exc)
    print("Luu y: lan dau dung yolo11m.pt can Internet de Ultralytics tai model.")

root = Path(__file__).resolve().parent
tracker_file = root / "trackers" / "traffic_botsort.yaml"
print("\n[OK] Tracker:" if tracker_file.exists() else "\n[FAIL] Tracker:", tracker_file)
print("Project folder:", root)

try:
    from app.config import get_app_settings
    settings = get_app_settings()
    local_plate = root / str(settings.get("anpr_local_model", "models/vn_license_plate.pt"))
    print("\nV14.0 ANPR:")
    if local_plate.exists():
        print("[OK] Dang uu tien model bien so Viet Nam local:", local_plate)
    else:
        print("[INFO] Chua co vn_license_plate.pt -> se dung model bien so du phong.")
    print("[OK] OCR async:", settings.get("ocr_async"), "| consensus reads:", settings.get("anpr_min_consensus_reads"))
    print("[OK] Video realtime playback:", settings.get("video_realtime_playback"), "| preview stride:", settings.get("preview_stride"))
except Exception as exc:
    print("[FAIL] Kiem tra cau hinh V14.0:", exc)
print("=" * 72)

print("\n[GOI Y] Sau khi test_system.py OK, chay them: python quality_check.py")
