"""Opt-in, REVIEW-ONLY detection of possible phone use by road users.

A visible phone is NOT proof that its owner is operating it.  A dedicated
rider-phone-use detector and motorcycle/person association are required for a
review flag.  The module never declares a traffic-law violation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import math
import re


PHONE_USE_CLASSES = {
    "rider_using_phone", "rider_using_mobile", "bike_rider_using_mobile",
    "bike_rider_riderusingmobile", "mobileusage", "phone_usage",
    "phone_use", "using_phone", "using_mobile", "using_mobile_phone", "driver_using_phone",
    "rider_phone_use", "biker_using_phone", "mobile_use",
}
PHONE_ONLY_CLASSES = {"phone", "mobile", "mobile_phone", "cell_phone", "smartphone"}


def normalize_label(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(value).lower())).strip("_")


def _intersection_over_a(box, container) -> float:
    x1 = max(float(box[0]), float(container[0]))
    y1 = max(float(box[1]), float(container[1]))
    x2 = min(float(box[2]), float(container[2]))
    y2 = min(float(box[3]), float(container[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    return inter / area


def _valid_box(box) -> bool:
    try:
        values = [float(v) for v in box]
        return len(values) == 4 and all(math.isfinite(v) for v in values) and values[2] > values[0] and values[3] > values[1]
    except (TypeError, ValueError, IndexError):
        return False


def classify_phone_observations(
    detections: Sequence[dict], people: Mapping[int, tuple], motorcycles: Mapping[int, tuple],
    *, min_overlap: float = 0.23,
) -> list[dict]:
    """Make conservative, uniquely-associated observations; NO legal judgments.

    A phone-only bounding box yields 'phone_visible', never 'suspected_use'.
    Direct rider-phone-use class without an associated rider+vehicle is withheld.
    """
    from .violation_engine import associate_riders

    riders_by_vehicle = associate_riders(motorcycles, people, min_overlap=0.20)
    associated = [(int(person_id), int(vehicle_id), people[person_id])
                  for vehicle_id, person_ids in riders_by_vehicle.items()
                  for person_id in person_ids if person_id in people]
    output = []
    seen = set()
    for item in detections:
        name = normalize_label(item.get("class_name", ""))
        kind = ("suspected_use" if name in PHONE_USE_CLASSES else
                "phone_visible" if name in PHONE_ONLY_CLASSES else "")
        box = item.get("xyxy")
        conf = float(item.get("confidence", 0))
        if not kind or not _valid_box(box) or not math.isfinite(conf) or not 0 <= conf <= 1:
            continue
        options = []
        for pid, mid, person_box in associated:
            overlap = _intersection_over_a(box, person_box)
            # A phone is very small, so intersection/phone area is meaningful.
            # Direct rider-use model boxes can span most of the rider's body.
            if overlap < min_overlap:
                continue
            options.append((overlap, pid, mid))
        options.sort(reverse=True)
        if not options or (len(options) > 1 and options[0][0] - options[1][0] < 0.05):
            continue  # ambiguous assignment, or no clearly linked road user
        _, person_id, vehicle_id = options[0]
        key = (person_id, vehicle_id, kind)
        if key in seen:
            continue
        seen.add(key)
        output.append({
            "type": kind,
            "label": ("Nghi dùng điện thoại • cần xác minh" if kind == "suspected_use"
                      else "Có điện thoại gần người • chưa xác định sử dụng"),
            "confidence": round(conf, 4),
            "xyxy": tuple(map(float, box)),
            "person_id": person_id,
            "vehicle_id": vehicle_id,
            "model_class": name,
            "status": "can_xac_minh",
        })
    return output


class PhoneUseDetector:
    """Dedicated opt-in YOLO model. No automatic weight download."""

    def __init__(self, model_path: str | Path, *, conf: float = 0.45,
                 imgsz: int = 832, device: object = "cpu"):
        path = Path(model_path)
        if not path.is_file() or path.stat().st_size < 100_000:
            raise FileNotFoundError(f"Chưa có model sử dụng điện thoại: {path}")
        from ultralytics import YOLO
        self.model = YOLO(str(path))
        self.names = self.model.names
        names = (self.names.values() if isinstance(self.names, dict) else self.names)
        normalized = {normalize_label(name) for name in names}
        if not (normalized & PHONE_USE_CLASSES):
            raise ValueError("Model không có nhãn sử dụng điện thoại khi lái xe; phát hiện 'phone' thôi chưa đủ")
        self.conf = max(0.10, min(float(conf), 0.95))
        self.imgsz = max(320, min(int(imgsz), 1280))
        self.device = device
        self.last_diagnostics = {}

    def predict(self, frame, people: Mapping[int, tuple], motorcycles: Mapping[int, tuple], *, max_crops=3) -> list[dict]:
        from .violation_engine import associate_riders
        import cv2
        self.last_diagnostics = {"status": "running", "raw": 0, "crops": 0, "associated": 0}
        raw = []
        def infer(image, offset=(0,0), scale=1.0, conf=None):
            result = self.model.predict(image, conf=self.conf if conf is None else conf,
                                        imgsz=self.imgsz, device=self.device, verbose=False)[0]
            for box in (result.boxes if result.boxes is not None else []):
                cls = int(box.cls.item())
                name = self.names[cls] if isinstance(self.names, dict) else self.names[cls]
                x1,y1,x2,y2 = [float(v) for v in box.xyxy[0].tolist()]
                ox,oy = offset
                raw.append({"class_name": name, "xyxy": (x1/scale+ox,y1/scale+oy,x2/scale+ox,y2/scale+oy),
                            "confidence": float(box.conf.item())})
        infer(frame)
        pairs = associate_riders(motorcycles, people, min_overlap=.20)
        existing = classify_phone_observations(raw, people, motorcycles)
        covered = {x['person_id'] for x in existing if x['type']=='suspected_use'}
        h,w = frame.shape[:2]
        for mid, ids in pairs.items():
            for pid in ids:
                if pid in covered or self.last_diagnostics['crops'] >= max_crops:
                    continue
                px,py,qx,qy = people[pid]
                mx,my,nx,ny = motorcycles[mid]
                # Try a rider crop first, then a wider rider + vehicle context.
                pad = max(8, .30*(qx-px))
                windows = [(px-pad,py-pad,qx+pad,qy+pad),
                           (min(px,mx)-pad,py-pad,max(qx,nx)+pad,max(qy,ny)+pad)]
                for xa,ya,xb,yb in windows:
                    if self.last_diagnostics['crops'] >= max_crops: break
                    x1=max(0,int(xa)); x2=min(w,int(xb))
                    y1=max(0,int(ya)); y2=min(h,int(yb))
                    if x2-x1 < 20 or y2-y1 < 20: continue
                    crop = frame[y1:y2,x1:x2]
                    scale = min(2.0, max(1.0, 640/max(crop.shape[:2])))
                    if scale > 1.0: crop = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                    infer(crop, (x1,y1), scale, conf=max(.30,self.conf-.15))
                    self.last_diagnostics['crops'] += 1
                    if any(x['person_id']==pid and x['type']=='suspected_use'
                           for x in classify_phone_observations(raw, people, motorcycles)):
                        break
        raw.sort(key=lambda x:x['confidence'],reverse=True)
        evidence = classify_phone_observations(raw, people, motorcycles)
        self.last_diagnostics.update(status='checked', raw=len(raw), associated=len(evidence), riders=sum(map(len,pairs.values())))
        return evidence
