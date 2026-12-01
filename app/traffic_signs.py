"""Nhận diện biển báo tùy chọn, không tự tải model không rõ nguồn.

Yêu cầu model YOLO chuyên dụng local, không tự gán nhãn COCO thành biển báo VN.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import json
import cv2
from .config import ROOT_DIR

# Chỉ dịch lớp đã biết. Những lớp lạ sẽ hiển thị nhãn gốc của weights.
VI_LABELS = {
    "stop": "Dừng lại", "stop sign": "Dừng lại", "no_entry": "Cấm đi ngược chiều",
    "no entry": "Cấm đi ngược chiều", "speed_limit_40": "Giới hạn 40 km/h",
    "speed_limit_50": "Giới hạn 50 km/h", "speed_limit_60": "Giới hạn 60 km/h",
    "speed_limit_80": "Giới hạn 80 km/h", "no_parking": "Cấm đỗ xe",
    "pedestrian_crossing": "Lối qua đường cho người đi bộ",
    "traffic light": "Đèn tín hiệu giao thông",
}


@dataclass(frozen=True)
class SignDetection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]
    raw_class: str


class TrafficSignDetector:
    def __init__(self, path, conf=0.4, imgsz=960, device='cpu'):
        self.path = Path(path)
        if not self.path.is_absolute():
            self.path = ROOT_DIR / self.path
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Thiếu model biển báo: {self.path}. Hãy tải model chuyên dụng có nguồn/giấy phép rõ ràng và cấu hình traffic_sign_model."
            )
        from ultralytics import YOLO
        self.model = YOLO(str(self.path))
        self.names = dict(enumerate(self.model.names)) if isinstance(self.model.names, list) else dict(self.model.names)
        if not self.names or not any(str(n).strip() for n in self.names.values()):
            raise ValueError("Model biển báo không có nhãn lớp hợp lệ")
        self.map_path = self.path.with_name('label-mapping.json')
        self.label_map = {}
        if self.map_path.exists():
            try:
                self.label_map = json.loads(self.map_path.read_text(encoding='utf-8'))
            except (ValueError, OSError):
                self.label_map = {}
        if self.path.suffix.lower() == '.onnx' and self.label_map:
            known = {str(x).upper() for x in self.label_map}
            available = {str(x).upper() for x in self.names.values()}
            if not known.intersection(available):
                raise ValueError('Model ONNX không cung cấp mã lớp biển báo trùng nhãn chuẩn; không suy diễn class_id thành tên biển. Cần model có metadata class đúng.')
        self.conf = float(conf)
        if not 0.0 < self.conf <= 1.0:
            raise ValueError("Ngưỡng confidence biển báo phải thuộc (0, 1]")
        self.imgsz = int(imgsz)
        if not 160 <= self.imgsz <= 2048:
            raise ValueError("Kích thước ảnh biển báo phải thuộc [160, 2048]")
        self.device = 'cpu' if self.path.suffix.lower() == '.onnx' else device

    def predict(self, frame):
        result = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                    device=self.device, verbose=False)[0]
        signs = []
        height, width = frame.shape[:2]
        for box in result.boxes:
            cls = int(box.cls.item())
            raw = str(self.names.get(cls, f'class_{cls}')).strip()
            score = float(box.conf.item())
            raw_coords = [float(x) for x in box.xyxy[0].tolist()]
            if (len(raw_coords) != 4 or not all(math.isfinite(v) for v in raw_coords)
                    or not math.isfinite(score) or not 0.0 <= score <= 1.0):
                continue
            x1, y1, x2, y2 = raw_coords
            coords = (max(0, min(width, round(x1))), max(0, min(height, round(y1))),
                      max(0, min(width, round(x2))), max(0, min(height, round(y2))))
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            signs.append(SignDetection(self.label_map.get(raw, VI_LABELS.get(raw.lower(), raw)), score, coords, raw))
        return signs

    @staticmethod
    def draw(frame, signs):
        annotated = frame.copy()
        for item in signs:
            x1, y1, x2, y2 = item.xyxy
            cv2.rectangle(annotated, (x1,y1),(x2,y2),(255,185,45),2)
            # OpenCV mặc định không vẽ được Unicode tiếng Việt: giữ nhãn tiếng Việt ở metadata.
            # Mã lớp hỗ trợ Unicode-independent overlay; tên tiếng Việt luôn ở metadata.
            code = item.raw_class if all(ord(ch)<128 for ch in item.raw_class) else 'SIGN'
            cv2.putText(annotated, f"{code[:15]} {item.confidence:.2f}", (x1, max(18,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,185,45),2,cv2.LINE_AA)
        return annotated
