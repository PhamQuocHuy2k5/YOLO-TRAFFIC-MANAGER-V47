from __future__ import annotations

"""Offline quality checks for V14.0 Modern UI Pro.

Không cần SQL Server, không cần tải YOLO weights. File này kiểm thử các phần logic
quan trọng bằng dữ liệu giả lập: lọc box trùng, ANPR voting/repair, video callback,
và xuất báo cáo Excel/PDF/CSV.
"""

import sys
import types
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Cho phép chạy quality_check ngay cả khi Ultralytics chưa được cài trong môi trường test.
try:
    import ultralytics  # noqa: F401
except Exception:
    fake = types.ModuleType("ultralytics")
    class _PlaceholderYOLO:  # chỉ để import app.detector/app.anpr
        def __init__(self, *args, **kwargs):
            pass
    fake.YOLO = _PlaceholderYOLO
    sys.modules["ultralytics"] = fake

from app.config import get_app_settings
from app.anpr import PlateObservation, PlateRecognizer, PlateTracker
from app.detector import Detection, TrafficDetector
from app.lane import RoadMarkingDetector
from app.reporting import export_report_csv, export_report_excel, export_report_pdf


PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------------------
# 1) Config sanity
# ---------------------------------------------------------------------------
settings = get_app_settings()
check("Confidence mặc định >= 0.35", float(settings["confidence"]) >= 0.35, str(settings["confidence"]))
check("Vehicle-only đang bật", bool(settings.get("vehicle_only")))
check("Video realtime playback bật", bool(settings.get("video_realtime_playback")))
check("Preview stride = 1", int(settings.get("preview_stride", 1)) == 1)
check("CPU inference stride = 1 ở profile chính xác", int(settings.get("cpu_inference_stride", 1)) == 1)
check("ANPR pattern Việt Nam bật", bool(settings.get("anpr_require_vietnam_pattern")))
check("CPU image <= 960px", int(settings.get("cpu_image_size", 9999)) <= 960, str(settings.get("cpu_image_size")))
check("CPU image TTA tắt để giảm latency", not bool(settings.get("cpu_tta_image", True)))
check("CPU tiling chỉ kích hoạt ảnh rất lớn", int(settings.get("cpu_tile_trigger", 0)) >= 2000, str(settings.get("cpu_tile_trigger")))
check("Lane detection mặc định bật", bool(settings.get("lane_detection_enabled")))
check("Lane stride tối ưu realtime", 1 <= int(settings.get("lane_frame_stride", 3)) <= 4, str(settings.get("lane_frame_stride")))
check("ANPR unique plate owner bật", bool(settings.get("anpr_unique_plate_owner")))



# ---------------------------------------------------------------------------
# 1b) UI Focus Preview static checks
# ---------------------------------------------------------------------------
gui_source = (ROOT / "app" / "gui.py").read_text(encoding="utf-8")
check("Sidebar compact <= 112px", "width=112" in gui_source)
check("Detect preview ưu tiên cột lớn", "grid_columnconfigure(0, weight=16)" in gui_source)
check("Right panel đủ rộng để đọc kết quả", "width=320" in gui_source)
check("Khung kết quả nhận diện cao hơn", "height=360" in gui_source and '("Consolas", 13)' in gui_source)
check("Có cửa sổ Kết quả lớn cập nhật realtime", "def open_result_window" in gui_source and "_result_window_text" in gui_source)
check("Preview padding tối thiểu", 'sticky="nsew", padx=2, pady=(0, 2)' in gui_source)
check("Có chế độ Tập trung", "⛶  Tập trung" in gui_source)
check("F11 bật chế độ tập trung", 'self.bind("<F11>"' in gui_source)

# ---------------------------------------------------------------------------
# 2) Detection post-filter / duplicate suppression
# ---------------------------------------------------------------------------
car_big = Detection((100, 100, 500, 420), 2, 0.92, "car")
car_nested = Detection((180, 160, 390, 330), 2, 0.76, "car")
truck_same_object = Detection((110, 105, 495, 415), 7, 0.65, "truck")
car_far = Detection((600, 120, 850, 350), 2, 0.88, "car")
low = Detection((50, 50, 120, 120), 2, 0.25, "car")

filtered = TrafficDetector._filter_final_detections(
    [car_big, car_nested, truck_same_object, car_far, low],
    confidence=0.40,
    settings=settings,
    frame_shape=(720, 1280),
)
check("Box lồng cùng xe bị loại", len(filtered) == 2, f"kept={[(d.eng_name, round(d.conf,2)) for d in filtered]}")
check("Box confidence thấp bị loại", all(d.conf >= 0.40 for d in filtered))

preview_items = [
    ("car", 0.92, 1, (100, 100, 500, 420)),
    ("truck", 0.70, 2, (110, 105, 495, 415)),
    ("car", 0.88, 3, (600, 120, 850, 350)),
]
preview_kept = TrafficDetector._suppress_display_duplicates(
    preview_items,
    float(settings.get("display_duplicate_iou", 0.68)),
    float(settings.get("display_containment", 0.86)),
)
check("Preview không vẽ car/truck chồng cùng vật thể", len(preview_kept) == 2, str(preview_kept))


# ---------------------------------------------------------------------------
# 3) Vietnam ANPR repair + consensus
# ---------------------------------------------------------------------------
repaired, penalty = PlateRecognizer._repair_vietnam_plate("34434567")
check("OCR positional repair 34434567 -> 34A-345.67", repaired == "34A-345.67", f"{repaired}, penalty={penalty}")
check("Biển chuẩn được nhận pattern", PlateRecognizer._is_vietnam_plate_pattern("34A-345.67"))
check("Chuỗi rác bị từ chối pattern", not PlateRecognizer._is_vietnam_plate_pattern("ABCDEFGH"))
check("Ô tô chấp nhận biển 98A-113.99", PlateRecognizer._pattern_matches_vehicle("98A-113.99", "Ô tô"))
check("Ô tô từ chối pattern kiểu xe máy 12G4-280.43", not PlateRecognizer._pattern_matches_vehicle("12G4-280.43", "Ô tô"))
check("Xe máy chấp nhận 59X3-123.45", PlateRecognizer._pattern_matches_vehicle("59X3-123.45", "Xe máy"))
central_geo = PlateRecognizer._candidate_geometry_score((70, 90, 230, 135), (180, 300), "Ô tô")
edge_geo = PlateRecognizer._candidate_geometry_score((0, 15, 80, 40), (180, 300), "Ô tô")
check("ANPR geometry ưu tiên biển đúng vùng xe", central_geo > edge_geo, f"central={central_geo:.2f}, edge={edge_geo:.2f}")

tracker = PlateTracker()
obs1 = PlateObservation("34A-345.67", "Trắng", "Tổ chức/cá nhân trong nước (biển trắng)", 0.90, 0.86)
obs2 = PlateObservation("34A-345.67", "Trắng", "Tổ chức/cá nhân trong nước (biển trắng)", 0.91, 0.88)
obs3 = PlateObservation("34A-345.67", "Trắng", "Tổ chức/cá nhân trong nước (biển trắng)", 0.89, 0.84)
for i, obs in enumerate((obs1, obs2, obs3), start=1):
    tracker.mark_attempt(1, "Ô tô", i * 10)
    tracker.update(1, "Ô tô", obs, i * 10)
rec = tracker.get(1)
check("Voting ANPR tạo stable_text đúng", rec is not None and rec.stable_text == "34A-345.67", rec.stable_text if rec else "None")
check("Consensus ANPR đủ mạnh", rec is not None and rec.consensus_strength >= float(settings.get("anpr_consensus_strength", 0.64)), f"{rec.consensus_strength:.3f}" if rec else "None")
check("Biển ổn định xuất hiện trong live_records", bool(tracker.live_records()))

noise_tracker = PlateTracker()
noise = [
    PlateObservation("34A-345.67", "Trắng", "x", 0.6, 0.55),
    PlateObservation("51A-999.99", "Trắng", "x", 0.6, 0.55),
    PlateObservation("65A-123.45", "Trắng", "x", 0.6, 0.55),
]
for i, obs in enumerate(noise, start=1):
    noise_tracker.mark_attempt(8, "Ô tô", i * 10)
    noise_tracker.update(8, "Ô tô", obs, i * 10)
check("Voting nhiễu không công bố biển thiếu đồng thuận", len(noise_tracker.live_records()) == 0)

owner_tracker = PlateTracker()
for tid, base in ((1, 0.93), (2, 0.70)):
    for i in range(3):
        ob = PlateObservation("98A-113.99", "Trắng", "x", base, base)
        owner_tracker.mark_attempt(tid, "Ô tô", 10 + i)
        owner_tracker.update(tid, "Ô tô", ob, 10 + i)
owner_live = owner_tracker.live_records(limit=10)
check("Một biển chỉ thuộc một track/xe", len(owner_live) == 1 and owner_live[0]["track_id"] == 1, str(owner_live))

# Lane synthetic: hai biên làn + nhiều vạch ngang kiểu zebra crossing.
lane_img = np.zeros((360, 640, 3), dtype=np.uint8)
cv2.line(lane_img, (120, 359), (275, 160), (255,255,255), 9)
cv2.line(lane_img, (520, 359), (365, 160), (255,255,255), 9)
for y in (255, 278, 301, 324):
    cv2.rectangle(lane_img, (220, y), (420, y+10), (255,255,255), -1)
lane_detector = RoadMarkingDetector(roi_top=0.38, smoothing=0.0)
lane_result = lane_detector.detect(lane_img)
check("Lane detector bắt được ít nhất một biên làn", lane_result.left_line is not None or lane_result.right_line is not None, str(lane_result))
check("Lane detector phát hiện vạch qua đường", lane_result.crosswalk, f"conf={lane_result.crosswalk_confidence:.2f}")


# ---------------------------------------------------------------------------
# 4) Synthetic image adaptive-speed pipeline
# ---------------------------------------------------------------------------
class _ImgScalar:
    def __init__(self, value): self.value = value
    def item(self): return self.value

class _ImgXY:
    def __init__(self, values): self.values = list(values)
    def tolist(self): return list(self.values)

class _ImgBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [_ImgScalar(cls_id)]
        self.conf = [_ImgScalar(conf)]
        self.xyxy = [_ImgXY(xyxy)]

class _ImgResult:
    def __init__(self, box):
        self.names = {2: "car"}
        self.boxes = [box]

class FakeImageModel:
    def __init__(self):
        self.predictor = None
        self.calls: list[dict] = []
    def predict(self, source=None, **kwargs):
        self.calls.append(dict(kwargs))
        if isinstance(source, list):
            return [_ImgResult(_ImgBox(2, 0.91, (40, 30, 220, 150))) for _ in source]
        return [_ImgResult(_ImgBox(2, 0.91, (120, 90, 620, 430)))]

class FakeImageDetector(TrafficDetector):
    def __init__(self):
        super().__init__()
        self.fake_model = FakeImageModel()
        self.class_ids = [2]
        self.runtime_anpr_enabled = False
        self.inference_device = "cpu"
        self.use_half = False
        self.device_label = "CPU"
    def load_model(self):
        return self.fake_model

img_path = ROOT / "samples" / "_quality_check_image.jpg"
cv2.imwrite(str(img_path), np.full((720, 1280, 3), 80, dtype=np.uint8))
img_output: Path | None = None
try:
    det_img = FakeImageDetector()
    progresses: list[float] = []
    stages: list[str] = []
    previews: list[str] = []
    img_result, img_summary, img_out = det_img.detect_image(
        img_path,
        confidence=0.38,
        progress_callback=lambda v: progresses.append(float(v)),
        status_callback=lambda m: stages.append(str(m)),
        frame_callback=lambda _f, meta: previews.append(str(meta.get("stage", ""))),
    )
    img_output = Path(img_out)
    check("Ảnh CPU nhỏ chỉ chạy 1 YOLO pass", len(det_img.fake_model.calls) == 1, f"predict_calls={len(det_img.fake_model.calls)}")
    first_kwargs = det_img.fake_model.calls[0] if det_img.fake_model.calls else {}
    check("Ảnh CPU dùng imgsz thích ứng", int(first_kwargs.get("imgsz", 0)) == int(settings.get("cpu_image_size", 960)), str(first_kwargs.get("imgsz")))
    check("Ảnh CPU không bật TTA", first_kwargs.get("augment") is False, str(first_kwargs.get("augment")))
    check("Ảnh hiển thị kết quả xe trước ANPR", "vehicles" in previews, str(previews))
    check("Progress ảnh đạt 100%", bool(progresses) and progresses[-1] >= 0.999, str(progresses[-3:] if progresses else []))
except Exception as exc:
    check("Adaptive image pipeline", False, repr(exc))
finally:
    try: img_path.unlink()
    except Exception: pass
    try:
        if img_output and img_output.exists(): img_output.unlink()
    except Exception: pass


# ---------------------------------------------------------------------------
# 5) Synthetic video end-to-end with fake YOLO tracker
#    Mục tiêu: bắt lỗi runtime/Callback/VideoWriter mà py_compile không bắt được.
# ---------------------------------------------------------------------------
class Scalar:
    def __init__(self, value): self.value = value
    def item(self): return self.value

class XY:
    def __init__(self, values): self.values = list(values)
    def tolist(self): return list(self.values)

class FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [Scalar(cls_id)]
        self.conf = [Scalar(conf)]
        self.xyxy = [XY(xyxy)]

class IDArray:
    def __init__(self, values): self.values = list(values)
    def __getitem__(self, idx): return Scalar(self.values[idx])

class FakeBoxes(list):
    def __init__(self, boxes, ids):
        super().__init__(boxes)
        self.id = IDArray(ids)

class FakeResult:
    def __init__(self, box, track_id=1):
        self.names = {2: "car"}
        self.boxes = FakeBoxes([box], [track_id])

class FakeModel:
    def __init__(self):
        self.predictor = None
        self.calls = 0
    def track(self, frame, **kwargs):
        self.calls += 1
        h, w = frame.shape[:2]
        # Chuyển từ trên xuống dưới qua counting line.
        y1 = 5 + self.calls * 7
        y2 = min(h - 2, y1 + 36)
        return [FakeResult(FakeBox(2, 0.90, (w*0.30, y1, w*0.62, y2)), 1)]

class FakeTrafficDetector(TrafficDetector):
    def __init__(self):
        super().__init__()
        self.fake_model = FakeModel()
        self.class_ids = [2]
        self.runtime_anpr_enabled = False
    def load_model(self):
        return self.fake_model

sample_dir = ROOT / "samples"
sample_dir.mkdir(exist_ok=True)
video_path = sample_dir / "_quality_check_input.mp4"
writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (320, 180))
for i in range(18):
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[:] = (20, 30, 40)
    cv2.putText(frame, f"F{i}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    writer.write(frame)
writer.release()

frames_seen: list[int] = []
synthetic_output: Path | None = None
try:
    det = FakeTrafficDetector()
    preview, summary, out = det.detect_video(
        video_path,
        confidence=0.40,
        frame_callback=lambda _f, a: frames_seen.append(int(a.get("frame", 0))),
        realtime_playback=False,
        roi_enabled=False,
        counting_enabled=False,
    )
    check("detect_video chạy hết không NameError runtime", preview is not None)
    check("Video preview callback chạy liên tục", len(frames_seen) >= 15, f"callbacks={len(frames_seen)}")
    synthetic_output = Path(out)
    check("Video output được tạo", synthetic_output.exists() and synthetic_output.stat().st_size > 1000, out)
    check("Synthetic video có summary Ô tô", int(summary.get("Ô tô", {}).get("count", 0)) >= 1, str(summary))
except Exception as exc:
    check("Synthetic video pipeline", False, repr(exc))
finally:
    try: video_path.unlink()
    except Exception: pass
    try:
        if synthetic_output and synthetic_output.exists():
            synthetic_output.unlink()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 6) Professional report export smoke test
# ---------------------------------------------------------------------------
now = datetime.now().replace(minute=0, second=0, microsecond=0)
bundle = {
    "sessions": [
        {"id": 1, "source_name": "cam01", "source_type": "video", "output_path": "a.mp4", "created_at": now - timedelta(hours=3), "total_objects": 12},
        {"id": 2, "source_name": "cam01", "source_type": "video", "output_path": "b.mp4", "created_at": now - timedelta(hours=2), "total_objects": 18},
        {"id": 3, "source_name": "cam01", "source_type": "video", "output_path": "c.mp4", "created_at": now - timedelta(hours=1), "total_objects": 15},
    ],
    "details": [
        {"detection_id":1,"source_name":"cam01","class_name":"Ô tô","quantity":8,"avg_confidence":0.91,"created_at":now-timedelta(hours=3)},
        {"detection_id":1,"source_name":"cam01","class_name":"Xe máy","quantity":4,"avg_confidence":0.88,"created_at":now-timedelta(hours=3)},
        {"detection_id":2,"source_name":"cam01","class_name":"Ô tô","quantity":11,"avg_confidence":0.92,"created_at":now-timedelta(hours=2)},
        {"detection_id":2,"source_name":"cam01","class_name":"Xe tải","quantity":7,"avg_confidence":0.87,"created_at":now-timedelta(hours=2)},
        {"detection_id":3,"source_name":"cam01","class_name":"Ô tô","quantity":9,"avg_confidence":0.93,"created_at":now-timedelta(hours=1)},
        {"detection_id":3,"source_name":"cam01","class_name":"Xe máy","quantity":6,"avg_confidence":0.86,"created_at":now-timedelta(hours=1)},
    ],
    "plates": [
        {"detection_id":2,"track_id":7,"vehicle_type":"Ô tô","plate_text":"34A-345.67","plate_color":"Trắng","plate_category":"Tổ chức/cá nhân trong nước","plate_confidence":0.91,"ocr_confidence":0.88,"created_at":now-timedelta(hours=2)},
        {"detection_id":3,"track_id":8,"vehicle_type":"Xe tải","plate_text":"51D-456.78","plate_color":"Vàng","plate_category":"Ô tô kinh doanh vận tải","plate_confidence":0.90,"ocr_confidence":0.87,"created_at":now-timedelta(hours=1)},
    ],
    "events": [
        {"detection_id":2,"source_name":"cam01","track_id":7,"class_name":"Ô tô","direction":"A→B","frame_index":120,"confidence":0.92,"created_at":now-timedelta(hours=2)},
        {"detection_id":3,"source_name":"cam01","track_id":8,"class_name":"Xe tải","direction":"B→A","frame_index":160,"confidence":0.89,"created_at":now-timedelta(hours=1)},
    ],
}
start = now - timedelta(days=1)
end = now + timedelta(hours=1)
report_files: list[Path] = []
try:
    xlsx = Path(export_report_excel(bundle, start, end))
    pdf = Path(export_report_pdf(bundle, start, end))
    csv = Path(export_report_csv(bundle, start, end))
    report_files = [xlsx, pdf, csv]
    check("Excel PRO xuất thành công", xlsx.exists() and xlsx.stat().st_size > 5000, str(xlsx))
    check("PDF PRO xuất thành công", pdf.exists() and pdf.stat().st_size > 3000, str(pdf))
    check("CSV xuất thành công", csv.exists() and csv.stat().st_size > 300, str(csv))
    chart_count = 0
    if xlsx.exists():
        with zipfile.ZipFile(xlsx, "r") as zf:
            chart_count = len([n for n in zf.namelist() if n.startswith("xl/charts/chart") and n.endswith(".xml")])
    check("Excel PRO có đủ >= 3 biểu đồ", chart_count >= 3, f"charts={chart_count}")
except Exception as exc:
    check("Report export smoke test", False, repr(exc))
finally:
    for item in report_files:
        try:
            if item.exists():
                item.unlink()
        except Exception:
            pass


print("\n" + "=" * 78)
print(f"V14.0 QUALITY CHECK: {PASS} PASS / {FAIL} FAIL")
print("=" * 78)
if FAIL:
    raise SystemExit(1)
