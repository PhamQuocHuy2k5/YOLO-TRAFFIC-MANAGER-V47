from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from math import hypot
from pathlib import Path
from typing import Callable, Iterable, Any

import cv2
import numpy as np
import time
from ultralytics import YOLO

from .config import OUTPUT_DIR, TRAFFIC_CLASSES, get_app_settings
from .anpr import PlateRecognizer, PlateTracker, AsyncPlateWorker
from .anpr_scheduler import choose_video_ocr_candidates
from .visual_labels import draw_traffic_box, render_label
from .smart_preprocess import assess_image, improve_visibility
from .lane import RoadMarkingDetector
from .crossing_v44 import SegmentCrossingCounter
from .traffic_signs import TrafficSignDetector  # legacy adapter, disabled in V47
from .phone_use import PhoneUseDetector
from .video_session_report import write_video_session_report
from .violation_engine import MotorcycleOccupancyTracker, OptionalHelmetDetector, HelmetEvidenceTracker, export_review_events, aggregate_helmet_observations, resolve_helmet_heads, headwear_display_label


class DetectionCancelled(Exception):
    """User requested a cooperative stop of the current detection operation."""


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}


@dataclass
class Detection:
    xyxy: tuple[float, float, float, float]
    cls_id: int
    conf: float
    eng_name: str


@dataclass
class TrackRecord:
    track_id: int
    first_frame: int
    last_frame: int
    class_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    class_hits: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    confidences: list[float] = field(default_factory=list)
    centers: list[tuple[int, float, float]] = field(default_factory=list)
    box_areas: list[float] = field(default_factory=list)

    def add(
        self,
        frame_index: int,
        vn_name: str,
        conf: float,
        xyxy: tuple[float, float, float, float],
    ) -> None:
        self.last_frame = frame_index
        # Bình chọn có trọng số: detection confidence cao có ảnh hưởng mạnh hơn.
        self.class_scores[vn_name] += conf * conf
        self.class_hits[vn_name] += 1
        self.confidences.append(conf)

        x1, y1, x2, y2 = xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        self.centers.append((frame_index, cx, cy))
        if len(self.centers) > 14:
            self.centers.pop(0)
        self.box_areas.append(max((x2 - x1) * (y2 - y1), 1.0))
        if len(self.box_areas) > 14:
            self.box_areas.pop(0)

    @property
    def hits(self) -> int:
        return len(self.confidences)

    @property
    def stable_class(self) -> str:
        if not self.class_scores:
            return ""
        return max(
            self.class_scores,
            key=lambda name: (self.class_scores[name], self.class_hits[name]),
        )

    @property
    def avg_conf(self) -> float:
        return sum(self.confidences) / len(self.confidences) if self.confidences else 0.0

    @property
    def median_area(self) -> float:
        if not self.box_areas:
            return 1.0
        values = sorted(self.box_areas)
        return values[len(values) // 2]

    def first_center(self) -> tuple[float, float] | None:
        if not self.centers:
            return None
        return self.centers[0][1], self.centers[0][2]

    def last_center(self) -> tuple[float, float] | None:
        if not self.centers:
            return None
        return self.centers[-1][1], self.centers[-1][2]

    def velocity(self) -> tuple[float, float]:
        if len(self.centers) < 2:
            return (0.0, 0.0)
        a = self.centers[max(0, len(self.centers) - 5)]
        b = self.centers[-1]
        dt = max(b[0] - a[0], 1)
        return ((b[1] - a[1]) / dt, (b[2] - a[2]) / dt)


@dataclass
class CrossingEvent:
    track_id: int
    class_name: str
    direction: str
    frame_index: int
    confidence: float
    x: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "direction": self.direction,
            "frame_index": self.frame_index,
            "confidence": self.confidence,
            "x": self.x,
        }


class TrafficDetector:
    """YOLO pretrained tối ưu cho phương tiện nhỏ và video cao tốc.

    V5 không train model mới. Các cải tiến chính:
    - Ảnh: kết hợp full-frame + overlapping tiles để tăng khả năng bắt xe nhỏ.
    - Hợp nhất box bằng NMS class-aware và loại box mâu thuẫn class có overlap lớn.
    - Video: BoT-SORT cấu hình riêng cho camera/drone, xử lý mọi frame.
    - Bình chọn class theo toàn bộ track để giảm car/truck/bus nhảy nhãn.
    - Lọc track chớp tắt và ghép tracklet đứt ngắn để giảm đếm trùng.
    """

    def __init__(self) -> None:
        settings = get_app_settings()
        self.model: YOLO | None = None
        self.class_ids: list[int] | None = None
        self.model_name: str | None = None
        self.requested_model: str = settings["model"]
        self.last_events: list[dict[str, Any]] = []
        self.last_analytics: dict[str, Any] = {}
        self.last_plates: list[dict[str, Any]] = []
        self.plate_recognizer: PlateRecognizer | None = None
        self.runtime_anpr_enabled: bool = bool(settings.get("anpr_enabled", True))
        self.runtime_lane_enabled: bool = bool(settings.get("lane_detection_enabled", True))
        self.runtime_sign_enabled: bool = False  # V47 decommissioned
        self.runtime_phone_enabled: bool = bool(settings.get("phone_use_enabled", False))
        self.phone_detector = None
        self.last_phone_results: list[dict[str, Any]] = []
        self._phone_sampled_flag_count = 0
        self.sign_detector = None
        self.last_signs: list[dict[str, Any]] = []
        self._last_sign_results = []
        self._sign_sampled_counts: dict[str, int] = defaultdict(int)
        self.lane_detector = RoadMarkingDetector(
            roi_top=float(settings.get("lane_roi_top", 0.42)),
            smoothing=float(settings.get("lane_smoothing", 0.72)),
        )
        self._last_lane_result = None
        self.inference_device, self.use_half, self.device_label = self._resolve_compute_device(settings)

    @staticmethod
    def _resolve_compute_device(settings: dict) -> tuple[object, bool, str]:
        """Tự chọn CUDA nếu có; CPU là fallback an toàn."""
        mode = str(settings.get("compute_device", "auto")).strip().lower()
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
            if cuda:
                try:
                    torch.backends.cudnn.benchmark = True
                    torch.set_float32_matmul_precision("high")
                except Exception:
                    pass
            if mode in {"auto", "cuda", "gpu", "0"}:
                if cuda:
                    name = torch.cuda.get_device_name(0)
                    return 0, bool(settings.get("half_on_cuda", True)), f"CUDA: {name}"
                return "cpu", False, "CPU"
            if mode == "cpu":
                return "cpu", False, "CPU"
            # Cho phép cấu hình device Ultralytics khác, ví dụ cuda:1.
            return mode, bool(cuda and settings.get("half_on_cuda", True)), str(mode)
        except Exception:
            return "cpu", False, "CPU"

    def _runtime_tuning(self, settings: dict, source: str) -> dict[str, int]:
        """Chọn mức tải phù hợp CPU/CUDA để preview realtime không bị ì.

        Ảnh tĩnh vẫn dùng cấu hình chất lượng cao. Video/camera tự giảm imgsz và
        tần suất ANPR trên CPU; CUDA giữ mức chi tiết cao hơn.
        """
        is_cuda = self.inference_device != "cpu"
        if source == "camera":
            infer_size = int(settings.get("cuda_camera_size" if is_cuda else "cpu_camera_size", settings["camera_size"]))
            inference_stride = int(settings.get("cuda_camera_inference_stride" if is_cuda else "cpu_camera_inference_stride", 1))
        else:
            infer_size = int(settings.get("cuda_video_size" if is_cuda else "cpu_video_size", settings["video_size"]))
            inference_stride = int(settings.get("cuda_inference_stride" if is_cuda else "cpu_inference_stride", 1))
        anpr_interval = int(settings.get("cuda_anpr_interval" if is_cuda else "cpu_anpr_interval", settings["anpr_interval"]))
        anpr_max = int(settings.get("cuda_anpr_max_vehicles_per_frame" if is_cuda else "cpu_anpr_max_vehicles_per_frame", settings["anpr_max_vehicles_per_frame"]))
        # Avoid OOM on 4/6 GB GTX/RTX while preserving high-res on larger cards.
        if is_cuda:
            from .gpu_profile import gpu_vram_gb, safe_inference_size
            infer_size = safe_inference_size(infer_size, gpu_vram_gb())
        return {
            "infer_size": infer_size,
            "inference_stride": max(1, inference_stride),
            "anpr_interval": max(1, anpr_interval),
            "anpr_max_vehicles": max(1, anpr_max),
        }

    def set_model(self, model_name: str) -> None:
        model_name = model_name.strip()
        if not model_name:
            return
        if model_name != self.requested_model:
            self.requested_model = model_name
            self.model = None
            self.class_ids = None
            self.model_name = None
            self.phone_detector = None

    def load_model(self) -> YOLO:
        if self.model is None:
            self.model_name = self.requested_model or get_app_settings()["model"]
            self.model = YOLO(self.model_name)
            names = self.model.names
            settings = get_app_settings()
            allowed_names = set(TRAFFIC_CLASSES)
            if bool(settings.get("vehicle_only", True)):
                allowed_names.discard("person")
            self.class_ids = [
                int(idx)
                for idx, name in names.items()
                if name in allowed_names
            ]
            if not self.class_ids:
                raise RuntimeError(
                    "Model hiện tại không có các lớp giao thông cần dùng. "
                    "Hãy dùng model COCO pretrained như yolo11s.pt/yolo11m.pt."
                )
        return self.model

    @staticmethod
    def is_image(path: str | Path) -> bool:
        return Path(path).suffix.lower() in IMAGE_EXTENSIONS

    @staticmethod
    def is_video(path: str | Path) -> bool:
        return Path(path).suffix.lower() in VIDEO_EXTENSIONS

    @staticmethod
    def _timestamp() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # ------------------------------------------------------------------
    # NMS / TILE HELPERS
    # ------------------------------------------------------------------
    @staticmethod
    def _iou(a: Detection, b: Detection) -> float:
        ax1, ay1, ax2, ay2 = a.xyxy
        bx1, by1, bx2, by2 = b.xyxy
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max((ax2 - ax1) * (ay2 - ay1), 1e-6)
        area_b = max((bx2 - bx1) * (by2 - by1), 1e-6)
        return inter / max(area_a + area_b - inter, 1e-6)

    @staticmethod
    def _intersection_over_min_area(a: Detection, b: Detection) -> float:
        """Intersection / area của box nhỏ hơn; bắt box lồng do tile/full-frame."""
        ax1, ay1, ax2, ay2 = a.xyxy
        bx1, by1, bx2, by2 = b.xyxy
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max((ax2 - ax1) * (ay2 - ay1), 1e-6)
        area_b = max((bx2 - bx1) * (by2 - by1), 1e-6)
        return inter / max(min(area_a, area_b), 1e-6)

    @classmethod
    def _nms(
        cls,
        detections: Iterable[Detection],
        iou_threshold: float,
        containment_threshold: float = 0.88,
    ) -> list[Detection]:
        remaining = sorted(detections, key=lambda d: d.conf, reverse=True)
        kept: list[Detection] = []
        while remaining:
            best = remaining.pop(0)
            kept.append(best)
            filtered: list[Detection] = []
            for det in remaining:
                iou = cls._iou(best, det)
                iom = cls._intersection_over_min_area(best, det)
                if iou >= iou_threshold or iom >= containment_threshold:
                    continue
                filtered.append(det)
            remaining = filtered
        return kept

    @classmethod
    def _fuse_detections(
        cls,
        detections: list[Detection],
        same_class_iou: float,
        conflict_iou: float,
        containment_iou: float = 0.84,
    ) -> list[Detection]:
        # 1) NMS riêng từng class để xóa box trùng từ full-frame và các tile.
        by_class: dict[int, list[Detection]] = defaultdict(list)
        for det in detections:
            by_class[det.cls_id].append(det)
        merged: list[Detection] = []
        for items in by_class.values():
            merged.extend(cls._nms(items, same_class_iou, containment_iou))

        # 2) Với cùng một vật thể nhưng model gán 2 class khác nhau, chỉ giữ nhãn
        # có confidence cao hơn khi overlap rất lớn. Điều này giảm car/truck/bus trùng.
        merged.sort(key=lambda d: d.conf, reverse=True)
        final: list[Detection] = []
        for det in merged:
            conflict = False
            for kept in final:
                if det.cls_id != kept.cls_id:
                    # A rider/person naturally overlaps a motorcycle, bicycle,
                    # car or bus. Never treat person-vs-vehicle containment as
                    # mutually exclusive classes. Otherwise the person box may
                    # disappear before helmet/occupancy analysis runs.
                    if (det.eng_name == "person") != (kept.eng_name == "person"):
                        continue
                    iou = cls._iou(det, kept)
                    iom = cls._intersection_over_min_area(det, kept)
                    if iou >= conflict_iou or iom >= containment_iou:
                        conflict = True
                        break
            if not conflict:
                final.append(det)
        return final

    @staticmethod
    def _tile_positions(length: int, tile: int, overlap: float) -> list[int]:
        if length <= tile:
            return [0]
        step = max(int(tile * (1.0 - overlap)), 1)
        positions = list(range(0, max(length - tile, 0) + 1, step))
        last = length - tile
        if positions[-1] != last:
            positions.append(last)
        return sorted(set(positions))

    @classmethod
    def _make_tiles(
        cls,
        image: np.ndarray,
        tile_size: int,
        overlap: float,
    ) -> list[tuple[int, int, np.ndarray]]:
        h, w = image.shape[:2]
        tile = min(tile_size, max(h, w))
        xs = cls._tile_positions(w, tile, overlap)
        ys = cls._tile_positions(h, tile, overlap)
        tiles: list[tuple[int, int, np.ndarray]] = []
        for y in ys:
            for x in xs:
                crop = image[y:min(y + tile, h), x:min(x + tile, w)]
                if crop.size:
                    tiles.append((x, y, crop))
        return tiles

    @staticmethod
    def _collect_result_detections(
        result,
        offset_x: int = 0,
        offset_y: int = 0,
        edge_penalty: float = 1.0,
        tile_shape: tuple[int, int] | None = None,
    ) -> list[Detection]:
        detections: list[Detection] = []
        if result.boxes is None:
            return detections

        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            eng_name = names[cls_id]
            if eng_name not in TRAFFIC_CLASSES:
                continue
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            if tile_shape is not None:
                th, tw = tile_shape
                margin = max(4.0, min(tw, th) * 0.01)
                touches_edge = (
                    x1 <= margin or y1 <= margin or
                    x2 >= tw - margin or y2 >= th - margin
                )
                if touches_edge:
                    conf *= edge_penalty

            detections.append(
                Detection(
                    xyxy=(x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                    cls_id=cls_id,
                    conf=conf,
                    eng_name=eng_name,
                )
            )
        return detections

    @classmethod
    def _filter_final_detections(
        cls,
        detections: list[Detection],
        confidence: float,
        settings: dict,
        frame_shape: tuple[int, int] | None = None,
    ) -> list[Detection]:
        """Lọc cuối: confidence thật, ngưỡng class, diện tích và box lồng/trùng."""
        min_area = 0.0
        if frame_shape is not None:
            h, w = frame_shape
            min_area = float(h * w) * float(settings.get("min_box_area_ratio", 0.0))
        filtered: list[Detection] = []
        for det in detections:
            threshold = max(
                float(confidence),
                float(settings.get("report_min_conf", 0.0)),
                float(settings.get("class_conf", {}).get(det.eng_name, 0.0)),
            )
            if det.conf < threshold:
                continue
            x1, y1, x2, y2 = det.xyxy
            area = max((x2 - x1) * (y2 - y1), 0.0)
            if min_area > 0.0 and area < min_area:
                continue
            filtered.append(det)
        return cls._fuse_detections(
            filtered,
            same_class_iou=float(settings.get("fusion_iou", 0.50)),
            conflict_iou=float(settings.get("conflict_iou", 0.58)),
            containment_iou=float(settings.get("containment_iou", 0.84)),
        )

    @staticmethod
    def _summary_from_detections(
        detections: list[Detection],
    ) -> dict[str, dict[str, float | int]]:
        confidences: dict[str, list[float]] = defaultdict(list)
        for det in detections:
            confidences[TRAFFIC_CLASSES[det.eng_name]].append(det.conf)
        return {
            name: {"count": len(values), "avg_conf": sum(values) / len(values)}
            for name, values in confidences.items()
        }

    @staticmethod
    def _draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
        annotated = image.copy()
        colors = {
            "person": (230, 120, 230),
            "bicycle": (80, 210, 120),
            "car": (80, 120, 255),
            "motorcycle": (70, 220, 130),
            "bus": (255, 190, 60),
            "truck": (30, 190, 245),
        }
        for det in detections:
            draw_traffic_box(annotated, det.eng_name, det.xyxy, det.conf,
                             colors.get(det.eng_name, (255,255,255)))
        return annotated

    def _get_plate_recognizer(self) -> PlateRecognizer:
        if self.plate_recognizer is None:
            self.plate_recognizer = PlateRecognizer()
        return self.plate_recognizer

    @staticmethod
    def _vehicle_crop(frame: np.ndarray, xyxy: tuple[float,float,float,float]) -> tuple[np.ndarray | None, tuple[int,int]]:
        h, w = frame.shape[:2]
        x1,y1,x2,y2 = xyxy
        pad_x = max(2, int((x2-x1)*0.03)); pad_y = max(2, int((y2-y1)*0.03))
        ix1=max(0,int(x1)-pad_x); iy1=max(0,int(y1)-pad_y)
        ix2=min(w,int(x2)+pad_x); iy2=min(h,int(y2)+pad_y)
        if ix2<=ix1 or iy2<=iy1: return None,(ix1,iy1)
        return frame[iy1:iy2, ix1:ix2], (ix1,iy1)

    @staticmethod
    def _draw_plate_tracks(
        annotated: np.ndarray,
        current_boxes: dict[int, tuple[float,float,float,float]],
        plate_tracker: PlateTracker,
        current_plate_boxes: dict[int, tuple[tuple[int,int,int,int], int]] | None = None,
        frame_index: int = 0,
        ttl_frames: int = 4,
    ) -> np.ndarray:
        current_plate_boxes = current_plate_boxes or {}
        for track_id, vehicle_box in current_boxes.items():
            rec = plate_tracker.get(track_id)
            if rec is None or not (plate_tracker._is_stable(rec) or rec.has_stable_color):
                continue
            x1,y1,x2,y2 = [int(v) for v in vehicle_box]
            label = (f"Biển số {rec.stable_text} | {rec.stable_color}" if plate_tracker._is_stable(rec)
                     else f"Màu biển {rec.stable_color} | Chưa đọc ký tự")
            render_label(annotated, label,
                         x1, y2+3, (0,255,255), above=False)
            cached = current_plate_boxes.get(track_id)
            if cached:
                pb, pb_frame = cached
                if frame_index - int(pb_frame) <= int(ttl_frames):
                    px1,py1,px2,py2 = pb
                    cv2.rectangle(annotated,(px1,py1),(px2,py2),(0,255,255),2)
        return annotated

    def _maybe_read_plate(
        self,
        frame: np.ndarray,
        track_id: int,
        vehicle_type: str,
        xyxy: tuple[float,float,float,float],
        frame_index: int,
        plate_tracker: PlateTracker,
        settings: dict,
    ) -> tuple[int,int,int,int] | None:
        if not settings.get("anpr_enabled", True) or not self.runtime_anpr_enabled:
            return None
        if not plate_tracker.should_read(
            track_id, frame_index, int(settings["anpr_interval"]), int(settings["anpr_max_reads_per_track"])
        ):
            return None
        crop, offset = self._vehicle_crop(frame, xyxy)
        if crop is None: return None
        plate_tracker.mark_attempt(track_id, vehicle_type, frame_index)
        obs = self._get_plate_recognizer().recognize_vehicle_crop(crop, vehicle_type)
        if obs is None:
            return None
        plate_tracker.update(track_id, vehicle_type, obs, frame_index)
        if obs.plate_box is None: return None
        ox,oy = offset; a,b,c,d = obs.plate_box
        return (ox+a, oy+b, ox+c, oy+d)

    def _schedule_plate_async(
        self, worker: AsyncPlateWorker, frame: np.ndarray, track_id: int, vehicle_type: str,
        xyxy: tuple[float,float,float,float], frame_index: int, plate_tracker: PlateTracker, settings: dict
    ) -> bool:
        if worker.is_pending(track_id):
            return False
        if not plate_tracker.should_read(track_id, frame_index, int(settings["anpr_interval"]), int(settings["anpr_max_reads_per_track"])):
            return False
        crop, offset = self._vehicle_crop(frame, xyxy)
        if crop is None:
            return False
        submitted = worker.submit(track_id, vehicle_type, crop, frame_index, offset)
        if submitted:
            plate_tracker.mark_attempt(track_id, vehicle_type, frame_index)
        return submitted

    @staticmethod
    def _collect_async_plates(
        worker: AsyncPlateWorker, plate_tracker: PlateTracker, plate_box_cache: dict[int, tuple[tuple[int,int,int,int], int]]
    ) -> None:
        for item in worker.collect():
            obs = item.observation
            if obs is None:
                continue
            plate_tracker.update(item.track_id, item.vehicle_type, obs, item.frame_index)
            if obs.plate_box is not None:
                ox, oy = item.offset
                a, b, c, d = obs.plate_box
                plate_box_cache[item.track_id] = ((ox+a, oy+b, ox+c, oy+d), int(item.frame_index))

    def _apply_lane_overlay(
        self, frame: np.ndarray, enabled: bool | None = None, refresh: bool = True,
        inference_frame=None, exclude_boxes=(), vehicle_boxes=()
    ) -> tuple[np.ndarray, dict[str, Any]]:
        settings = get_app_settings()
        use_lane = bool(settings.get("lane_detection_enabled", True)) if enabled is None else bool(enabled)
        use_lane = use_lane and bool(self.runtime_lane_enabled)
        if not use_lane:
            return frame, {"lane_enabled": False}
        try:
            if refresh or self._last_lane_result is None:
                self._last_lane_result = self.lane_detector.detect(inference_frame if inference_frame is not None else frame, exclude_boxes=exclude_boxes)
            annotated, result = self.lane_detector.draw(frame, self._last_lane_result)
            contacts = self.lane_detector.contact_candidates(result.occluded_markings, vehicle_boxes, frame.shape) if refresh else []
            for x1,y1,x2,y2 in contacts:
                render_label(annotated, "Nghi xe đè vạch - cần xác minh", x1, y2, (0,170,255))
            return annotated, {"lane_enabled": True, **result.as_dict(), "suspected_marking_contact_count": len(contacts)}
        except Exception as exc:
            return frame, {"lane_enabled": True, "lane_error": str(exc)}

    # ------------------------------------------------------------------
    # IMAGE
    # ------------------------------------------------------------------
    def validate_phone_model(self) -> None:
        if not self.runtime_phone_enabled:
            return
        if self.phone_detector is not None:
            return
        from .config import ROOT_DIR
        settings = get_app_settings()
        model_path = Path(settings.get("phone_use_model", "models/phone_use.pt"))
        if not model_path.is_absolute():
            model_path = ROOT_DIR / model_path
        object_path = Path(self.requested_model or settings["model"])
        if not object_path.is_absolute(): object_path = ROOT_DIR / object_path
        self.phone_detector = PhoneUseDetector(
            model_path, object_model_path=object_path, pose_path=ROOT_DIR / "yolo11n-pose.pt", conf=settings.get("phone_use_conf", 0.50),
            imgsz=settings.get("phone_use_imgsz", 832), device=self.inference_device,
        )

    def _apply_phone_overlay(self, display_frame, *, frame_index=0, force=False,
                             inference_frame=None, people=None, motorcycles=None, headwear=None):
        """Opt-in phone-use review, sampled frames only, never stale overlays."""
        self.last_phone_results = []
        if not self.runtime_phone_enabled:
            return display_frame
        settings = get_app_settings()
        if not force and frame_index % int(settings.get("phone_use_stride", 8)) != 0:
            return display_frame
        try:
            self.validate_phone_model()
            evidence = self.phone_detector.predict(
                inference_frame if inference_frame is not None else display_frame,
                people or {}, motorcycles or {}, max_crops=12 if force else 3, headwear=headwear,
            )
        except Exception as exc:
            # Fail open for core YOLO/ANPR: optional phone model must not stop work.
            self.runtime_phone_enabled = False
            self.last_analytics["phone_model_warning"] = str(exc)
            return display_frame
        self.last_phone_results = evidence
        self.last_analytics["phone_diagnostics"] = dict(getattr(self.phone_detector, "last_diagnostics", {}))
        for item in evidence:
            if item.get("type") in {"suspected_use", "suspected_one_hand"}:
                self._phone_sampled_flag_count += 1
            x1, y1, x2, y2 = map(int, item["xyxy"])
            color = (0, 170, 255) if item.get("type") in {"suspected_use", "suspected_one_hand"} else (180, 180, 90)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            score = float(item.get("confidence", 0))
            level = item.get("review_level", "review")
            text = item["label"].split(" •")[0]
            if level == "pose_only":
                suffix = "điểm khớp"
            elif level == "strong" and item.get("evidence") in {"phone_near_wrist", "dedicated_and_phone_wrist"}:
                suffix = "khớp tay"
            elif level == "strong":
                suffix = "dấu hiệu mạnh"
            else:
                suffix = "cần xác minh"
            render_label(display_frame, f"{text} {score:.0%} ({suffix})", x1, y1, color)
        return display_frame

    def validate_traffic_sign_model(self) -> None:
        """Fail early on a missing/invalid model; called before long-running inference."""
        if not self.runtime_sign_enabled:
            return
        if self.sign_detector is None:
            settings = get_app_settings()
            self.sign_detector = TrafficSignDetector(
                settings["traffic_sign_model"], conf=settings["traffic_sign_conf"],
                imgsz=settings["traffic_sign_imgsz"], device=self.inference_device,
            )

    def _apply_sign_overlay(self, frame, frame_index=0, force=False, inference_frame=None):
        if not self.runtime_sign_enabled:
            self.last_signs = []
            self._last_sign_results = []
            return frame
        self.validate_traffic_sign_model()
        settings = get_app_settings()
        if force or frame_index % int(settings["traffic_sign_stride"]) == 0:
            self._last_sign_results = self.sign_detector.predict(frame if inference_frame is None else inference_frame)
            for detected_sign in self._last_sign_results:
                self._sign_sampled_counts[detected_sign.label] += 1
        self.last_signs = [dict(label=x.label, confidence=x.confidence,
                                xyxy=x.xyxy, raw_class=x.raw_class)
                           for x in self._last_sign_results]
        return self.sign_detector.draw(frame, self._last_sign_results)

    def detect_image(
        self,
        image_path: str | Path,
        confidence: float = 0.22,
        progress_callback: Callable[[float], None] | None = None,
        status_callback: Callable[[str], None] | None = None,
        frame_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        stop_callback: Callable[[], bool] | None = None,
    ) -> tuple[object, dict[str, dict[str, float | int]], str]:
        """Nhận diện ảnh tĩnh theo profile thích ứng CPU/CUDA.

        V12.1 tránh các bước cực nặng trên CPU (TTA + tile không cần thiết + OCR
        quá nhiều xe), nhưng vẫn giữ chế độ chất lượng cao trên CUDA. Kết quả xe
        được callback sớm trước khi ANPR hoàn tất để giao diện không có cảm giác
        đứng hình.
        """
        def emit(progress: float, message: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(max(0.0, min(float(progress), 1.0)))
                except Exception:
                    pass
            if status_callback is not None:
                try:
                    status_callback(message)
                except Exception:
                    pass

        def check_stop() -> None:
            if stop_callback is not None and stop_callback():
                raise DetectionCancelled("Người dùng đã dừng nhận diện ảnh.")

        check_stop()
        settings = get_app_settings()
        self.last_events = []
        self.last_analytics = {}
        self.last_plates = []
        self.last_helmet_counts = {}
        self.lane_detector.reset()
        self.last_signs = []
        self._last_sign_results = []
        self._sign_sampled_counts.clear()
        self.last_phone_results = []
        self._phone_sampled_flag_count = 0
        self._last_lane_result = None
        path = Path(image_path)

        emit(0.03, "Đang nạp mô hình YOLO...")
        model = self.load_model()
        check_stop()

        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError("Không thể đọc ảnh đầu vào.")

        is_cuda = self.inference_device != "cpu"
        image_size = int(settings.get("cuda_image_size" if is_cuda else "cpu_image_size", settings["image_size"]))
        use_tta = bool(settings.get("cuda_tta_image" if is_cuda else "cpu_tta_image", settings["tta_image"]))
        tile_trigger = int(settings.get("cuda_tile_trigger" if is_cuda else "cpu_tile_trigger", settings["tile_trigger"]))
        anpr_limit = int(settings.get("image_anpr_max_vehicles_cuda" if is_cuda else "image_anpr_max_vehicles_cpu", 12 if is_cuda else 5))
        anpr_high_accuracy = bool(settings.get("image_anpr_high_accuracy_cuda" if is_cuda else "image_anpr_high_accuracy_cpu", is_cuda))

        # Still images prioritize coverage; leave realtime budgets unchanged.
        if settings.get("anpr_quality_image_mode", True):
            anpr_limit = max(anpr_limit, int(settings.get("anpr_quality_image_limit", 20)))
            anpr_high_accuracy = True

        infer_conf = max(0.08, min(float(confidence) * 0.75, float(confidence)))
        all_detections: list[Detection] = []

        emit(0.10, f"Đang nhận diện phương tiện ({'GPU' if is_cuda else 'CPU'} {image_size}px)...")
        full_result = model.predict(
            source=image,
            conf=infer_conf,
            iou=float(settings["iou"]),
            imgsz=image_size,
            max_det=int(settings["max_det"]),
            augment=use_tta,
            agnostic_nms=bool(settings["agnostic_nms"]),
            classes=self.class_ids,
            device=self.inference_device,
            half=self.use_half,
            verbose=False,
        )[0]
        check_stop()
        all_detections.extend(self._collect_result_detections(full_result))

        # V42: one extra, optional YOLO pass on a visibility-enhanced copy of
        # unusually dark/low-contrast STILL images. Preserve original pixels
        # for ANPR, evidence and display; preserve genuine model confidences.
        image_quality = assess_image(image)
        self.last_analytics["image_quality"] = {
            "mean_luminance": round(image_quality.mean_luminance, 2),
            "dynamic_range": round(image_quality.dynamic_range, 2),
            "detail_variance": round(image_quality.detail_variance, 2),
            "extra_inference": False,
            "reason": image_quality.reason or "binh_thuong",
        }
        if (
            bool(settings.get("smart_image_retry_enabled", True))
            and image_quality.retry_recommended
            and image.shape[0] * image.shape[1] <= int(settings.get("smart_image_max_pixels", 12000000))
        ):
            emit(0.32, "Ảnh thiếu sáng/tương phản: đang kiểm tra lại bằng CLAHE...")
            check_stop()
            enhanced = improve_visibility(image, image_quality)
            try:
                extra_results = model.predict(
                    source=enhanced,
                    conf=infer_conf,
                    iou=float(settings["iou"]),
                    imgsz=image_size,
                    max_det=int(settings["max_det"]),
                    augment=False,
                    agnostic_nms=bool(settings["agnostic_nms"]),
                    classes=self.class_ids,
                    device=self.inference_device,
                    half=self.use_half,
                    verbose=False,
                )
                check_stop()
                all_detections.extend(self._collect_result_detections(extra_results[0]))
                self.last_analytics["image_quality"]["extra_inference"] = True
            except DetectionCancelled:
                raise
            except Exception as exc:
                # A failure in optional enhancement must not break original YOLO.
                self.last_analytics["image_quality"]["retry_error"] = type(exc).__name__

        h, w = image.shape[:2]
        emit(0.40, "Đang lọc box trùng và sai lớp...")

        # Tiling chỉ dùng cho ảnh thực sự lớn. Đây là nguyên nhân làm ảnh CPU chậm
        # nhiều lần ở V12 vì một ảnh có thể bị YOLO chạy lại trên nhiều tile.
        if settings["image_tiling"] and max(h, w) >= tile_trigger:
            tiles = self._make_tiles(
                image,
                int(settings["tile_size"]),
                float(settings["tile_overlap"]),
            )
            if len(tiles) > 1:
                emit(0.46, f"Ảnh lớn: đang quét chi tiết {len(tiles)} vùng...")
                batch_images = [crop for _, _, crop in tiles]
                tile_results = model.predict(
                    source=batch_images,
                    conf=infer_conf,
                    iou=float(settings["iou"]),
                    imgsz=int(settings["tile_size"]),
                    max_det=int(settings["max_det"]),
                    augment=False,
                    agnostic_nms=bool(settings["agnostic_nms"]),
                    classes=self.class_ids,
                    device=self.inference_device,
                    half=self.use_half,
                    verbose=False,
                )
                check_stop()
                for (x, y, crop), result in zip(tiles, tile_results):
                    all_detections.extend(
                        self._collect_result_detections(
                            result,
                            offset_x=x,
                            offset_y=y,
                            edge_penalty=float(settings["tile_edge_penalty"]),
                            tile_shape=crop.shape[:2],
                        )
                    )

        fused = self._fuse_detections(
            all_detections,
            same_class_iou=float(settings["fusion_iou"]),
            conflict_iou=float(settings["conflict_iou"]),
            containment_iou=float(settings.get("containment_iou", 0.84)),
        )
        fused = self._filter_final_detections(
            fused, float(confidence), settings, image.shape[:2]
        )

        annotated = self._draw_detections(image, fused)
        summary = self._summary_from_detections(fused)
        resolved = {}
        # Optional, independently trained helmet/no-helmet model. Missing
        # weights must never turn ordinary people into alleged violations.
        if bool(getattr(self, "runtime_helmet_enabled", settings.get("violation_helmet_enabled", False))):
            from .config import ROOT_DIR
            helmet_path = Path(settings.get("violation_helmet_model", "models/helmet.pt"))
            if not helmet_path.is_absolute():
                helmet_path = ROOT_DIR / helmet_path
            try:
                helmet_ai = OptionalHelmetDetector(
                helmet_path, settings.get("violation_helmet_conf", .45), self.inference_device,
                settings.get("violation_helmet_imgsz", 832),
                show_binary_helmet_candidate=True, show_binary_no_helmet_candidate=True
                )
            except Exception as exc:
                helmet_ai = None
                self.last_analytics["helmet_warning"] = f"Không thể nạp model mũ: {exc}"
                self.last_helmet_counts = {"Không xác định": sum(d.eng_name == "person" for d in fused)}
                self.last_analytics["helmet_counts"] = self.last_helmet_counts
            if helmet_ai is not None:
                persons = {i:d.xyxy for i,d in enumerate(fused) if d.eng_name == "person"}
                try:
                    helmet_boxes = helmet_ai.predict(image, persons, max_rois=12)
                except Exception as exc:
                    helmet_boxes = []
                    self.last_analytics["helmet_warning"] = f"Lỗi suy luận model mũ: {exc}"
                self.last_analytics["helmet_model_supports_sun_hat"] = bool(helmet_ai.supports_sun_hat)
                if not helmet_ai.supports_sun_hat and not self.last_analytics.get("helmet_warning"):
                    self.last_analytics["helmet_warning"] = (
                        "Model 2 lớp: không phân biệt đáng tin cậy mũ bảo hiểm và nón thường. "
                        "Nghi không đội nón là dự đoán no_helmet, chưa loại trừ nón thường; không phải kết luận vi phạm."
                    )
                resolved = resolve_helmet_heads(persons, helmet_boxes)
                helmet_counts = {"Mũ bảo hiểm": 0, "Nón thường/che nắng": 0, "Có mũ - chưa rõ loại": 0,
                                 "Không đội nón": 0, "Nghi không đội nón": 0, "Không xác định": len(persons)-len(resolved)}
                for observation in resolved.values():
                    x1,y1,x2,y2=map(int,observation["xyxy"])
                    state=observation["type"]
                    title, key, color = headwear_display_label(
                        state, tentative=bool(observation.get("tentative", False))
                    )
                    helmet_counts[key] += 1
                    cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
                    render_label(annotated,f"{title} {observation['confidence']:.0%}",x1,y1,color)
                for pid, box in persons.items():
                    if pid not in resolved:
                        render_label(annotated, "Chưa rõ đội nón", int(box[0]), int(box[1]+.20*(box[3]-box[1])), (140,140,140))
                self.last_helmet_counts = helmet_counts
                self.last_analytics["helmet_counts"] = helmet_counts

        emit(0.60, f"Đã nhận diện {len(fused)} đối tượng. Đang chuẩn bị ANPR...")

        # Hiện kết quả xe ngay; ANPR tiếp tục ở background thread của GUI.
        if frame_callback is not None:
            try:
                frame_callback(annotated.copy(), {"stage": "vehicles", "summary": summary})
            except Exception:
                pass

        if settings.get("anpr_enabled", True) and self.runtime_anpr_enabled:
            plate_records = []
            vehicle_dets = [d for d in fused if d.eng_name in {"car", "motorcycle", "bus", "truck"}]

            # Xe lớn, confidence cao được ưu tiên vì biển số có đủ pixel để OCR.
            min_vehicle_width = int(settings.get("anpr_min_vehicle_width", 90))
            readable: list[tuple[float, Detection]] = []
            for det in vehicle_dets:
                bw = max(0.0, det.xyxy[2] - det.xyxy[0])
                bh = max(0.0, det.xyxy[3] - det.xyxy[1])
                if bw < min_vehicle_width or bh < 35:
                    continue
                score = bw * bh * max(float(det.conf), 0.05)
                readable.append((score, det))
            readable.sort(key=lambda item: item[0], reverse=True)
            selected = [det for _, det in readable[:anpr_limit]]

            global_observations = {}
            if selected and bool(settings.get("anpr_global_multi_enabled", True)) and len(selected) >= 2:
                try:
                    global_observations = self._get_plate_recognizer().recognize_frame_multi(
                        image,[(d.xyxy, TRAFFIC_CLASSES[d.eng_name]) for d in selected],
                        high_accuracy=anpr_high_accuracy,
                    )
                except Exception:
                    global_observations = {}  # Safe fallback; original per-vehicle OCR remains.
            if selected:
                emit(0.64, f"Đang đọc biển số 0/{len(selected)}...")

            for idx, det in enumerate(selected):
                check_stop()
                crop, offset = self._vehicle_crop(image, det.xyxy)
                if crop is None:
                    continue
                obs = global_observations.get(idx)
                if obs is None or not obs.text:
                    fallback = self._get_plate_recognizer().recognize_vehicle_crop(
                        crop, TRAFFIC_CLASSES[det.eng_name],
                        high_accuracy=anpr_high_accuracy,
                        allow_color_only=True,
                    )
                    # Valid OCR from either route beats a color-only result.
                    if fallback is not None and (fallback.text or obs is None):
                        obs = fallback
                check_stop()
                if obs is not None:
                    rec = {
                        "track_id": idx + 1,
                        "vehicle_type": TRAFFIC_CLASSES[det.eng_name],
                        **obs.as_dict(),
                    }
                    plate_records.append(rec)
                    x1, y1, x2, y2 = [int(v) for v in det.xyxy]
                    label = (f"Biển số {obs.text} | {obs.plate_color}" if obs.text else
                             f"Màu biển: {obs.plate_color} | Chưa đọc được ký tự")
                    render_label(annotated, label,
                                 x1, y2+3, (0,255,255), above=False)
                    if obs.plate_box:
                        ox, oy = offset
                        a, b, c, d = obs.plate_box
                        cv2.rectangle(annotated, (ox + a, oy + b), (ox + c, oy + d), (0, 255, 255), 2)
                    if frame_callback is not None:
                        try:
                            frame_callback(annotated.copy(), {"stage": "anpr", "summary": summary, "plates": plate_records})
                        except Exception:
                            pass

                progress = 0.64 + 0.27 * ((idx + 1) / max(len(selected), 1))
                emit(progress, f"Đang đọc biển số {idx + 1}/{len(selected)}...")

            best_by_text: dict[str, dict[str, Any]] = {}
            for rec in plate_records:
                key = str(rec.get("plate_text", "")).replace("-", "").replace(".", "")
                score = float(rec.get("ocr_confidence", 0.0)) * float(rec.get("plate_confidence", 0.0))
                previous = best_by_text.get(key)
                old_score = (
                    float(previous.get("ocr_confidence", 0.0)) * float(previous.get("plate_confidence", 0.0))
                    if previous else -1.0
                )
                if key and score > old_score:
                    best_by_text[key] = rec
            # Preserve a color-only result separately for each vehicle;
            # never deduplicate blank OCR into a fabricated shared identity.
            color_only = [rec for rec in plate_records if not rec.get("plate_text")]
            self.last_plates = list(best_by_text.values()) + color_only
            self.last_analytics['plate_scan'] = {'eligible':len(readable), 'attempted':len(selected),
                'accepted':len(best_by_text), 'color_only':len(color_only),
                'global_matches':len(global_observations), 'vehicles':len(vehicle_dets)}

        check_stop()
        # V13: nhận diện vạch/làn đường trên ảnh gốc rồi ghép overlay lên kết quả cuối.
        if self.runtime_lane_enabled and bool(settings.get("lane_detection_enabled", True)):
            lane_base, lane_meta = self._apply_lane_overlay(image, True, exclude_boxes=[d.xyxy for d in fused], vehicle_boxes=[d.xyxy for d in fused if d.eng_name != "person"])
            # Chỉ lấy nét vạch bằng cách blend phần khác biệt để không che box YOLO/ANPR.
            diff = cv2.absdiff(lane_base, image)
            mask = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(mask, 12, 255, cv2.THRESH_BINARY)
            annotated[mask > 0] = lane_base[mask > 0]
            self.last_analytics.update(lane_meta)

        check_stop()
        annotated = self._apply_phone_overlay(
            annotated, force=True, inference_frame=image,
            people={i: d.xyxy for i, d in enumerate(fused) if d.eng_name == "person"},
            motorcycles={i: d.xyxy for i, d in enumerate(fused) if d.eng_name in {"motorcycle", "bicycle"}},
            headwear=resolved,
        )
        self.last_analytics["phone_use_observations"] = list(self.last_phone_results)
        check_stop()
        emit(0.94, "Đang lưu ảnh kết quả...")
        check_stop()
        output_path = OUTPUT_DIR / f"detected_{path.stem}_{self._timestamp()}.jpg"
        if not cv2.imwrite(str(output_path), annotated):
            raise RuntimeError("Không thể lưu ảnh kết quả.")
        emit(1.0, "Hoàn tất")
        return annotated, summary, str(output_path)

    # ------------------------------------------------------------------
    # VIDEO / TRACKING
    # ------------------------------------------------------------------
    @staticmethod
    def _record_track(
        tracks: dict[int, TrackRecord],
        track_id: int,
        frame_index: int,
        vn_name: str,
        conf: float,
        xyxy: tuple[float, float, float, float],
    ) -> None:
        if track_id not in tracks:
            tracks[track_id] = TrackRecord(track_id, frame_index, frame_index)
        tracks[track_id].add(frame_index, vn_name, conf, xyxy)

    @staticmethod
    def _direction_similarity(a: TrackRecord, b: TrackRecord) -> float:
        avx, avy = a.velocity()
        bvx, bvy = b.velocity()
        an = hypot(avx, avy)
        bn = hypot(bvx, bvy)
        if an < 1e-6 or bn < 1e-6:
            return 1.0
        return (avx * bvx + avy * bvy) / (an * bn)

    @classmethod
    def _can_merge_tracklets(
        cls,
        a: TrackRecord,
        b: TrackRecord,
        frame_diag: float,
        max_gap: int,
        max_distance_ratio: float,
    ) -> bool:
        if a.stable_class != b.stable_class:
            return False
        gap = b.first_frame - a.last_frame
        if gap <= 0 or gap > max_gap:
            return False
        last = a.last_center()
        first = b.first_center()
        if last is None or first is None:
            return False

        avx, avy = a.velocity()
        predicted = (last[0] + avx * gap, last[1] + avy * gap)
        dist = hypot(first[0] - predicted[0], first[1] - predicted[1])
        if dist / max(frame_diag, 1.0) > max_distance_ratio:
            return False

        area_ratio = b.median_area / max(a.median_area, 1.0)
        if area_ratio < 0.45 or area_ratio > 2.20:
            return False

        if cls._direction_similarity(a, b) < 0.15:
            return False
        return True

    @staticmethod
    def _merge_records(a: TrackRecord, b: TrackRecord) -> TrackRecord:
        merged = TrackRecord(a.track_id, a.first_frame, b.last_frame)
        for name, value in a.class_scores.items():
            merged.class_scores[name] += value
        for name, value in b.class_scores.items():
            merged.class_scores[name] += value
        for name, value in a.class_hits.items():
            merged.class_hits[name] += value
        for name, value in b.class_hits.items():
            merged.class_hits[name] += value
        merged.confidences = a.confidences + b.confidences
        merged.centers = (a.centers + b.centers)[-14:]
        merged.box_areas = (a.box_areas + b.box_areas)[-14:]
        return merged

    @classmethod
    def _merge_tracklets(
        cls,
        records: list[TrackRecord],
        frame_diag: float,
        max_gap: int,
        max_distance_ratio: float,
    ) -> list[TrackRecord]:
        if not records:
            return []
        records = sorted(records, key=lambda r: (r.first_frame, r.track_id))
        merged: list[TrackRecord] = []
        for record in records:
            candidate_index = None
            candidate_distance = None
            for idx in range(len(merged) - 1, -1, -1):
                prev = merged[idx]
                gap = record.first_frame - prev.last_frame
                if gap > max_gap:
                    break
                if not cls._can_merge_tracklets(
                    prev, record, frame_diag, max_gap, max_distance_ratio
                ):
                    continue
                p1 = prev.last_center()
                p2 = record.first_center()
                if p1 is None or p2 is None:
                    continue
                dist = hypot(p2[0] - p1[0], p2[1] - p1[1])
                if candidate_distance is None or dist < candidate_distance:
                    candidate_distance = dist
                    candidate_index = idx
            if candidate_index is None:
                merged.append(record)
            else:
                merged[candidate_index] = cls._merge_records(
                    merged[candidate_index], record
                )
        return merged

    @staticmethod
    def _roi_polygon(width: int, height: int, bounds: tuple[float, float, float, float]) -> np.ndarray:
        left, top, right, bottom = bounds
        return np.array([
            [int(width * left), int(height * top)],
            [int(width * right), int(height * top)],
            [int(width * right), int(height * bottom)],
            [int(width * left), int(height * bottom)],
        ], dtype=np.int32)

    @staticmethod
    def _mask_to_roi(frame: np.ndarray, polygon: np.ndarray) -> np.ndarray:
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        return cv2.bitwise_and(frame, frame, mask=mask)

    @staticmethod
    def _draw_tracking_frame(
        frame: np.ndarray,
        display_detections: list[tuple[str, float, int, tuple[float, float, float, float]]],
        roi_polygon: np.ndarray | None,
        line_y: int | None,
        class_counts: dict[str, int],
        direction_counts: dict[str, int],
        live_fps: float,
    ) -> np.ndarray:
        annotated = frame.copy()
        colors = {
            "person": (230, 120, 230),
            "bicycle": (80, 210, 120),
            "car": (80, 120, 255),
            "motorcycle": (70, 220, 130),
            "bus": (255, 190, 60),
            "truck": (30, 190, 245),
        }

        # V11.2: chỉ vẽ detection đã qua ngưỡng cuối. Trước đây phần thống kê đã lọc
        # nhưng preview vẫn vẽ raw YOLO box confidence thấp, khiến giao diện trông sai rất nhiều.
        for eng_name, conf, track_id, xyxy in display_detections:
            draw_traffic_box(annotated, eng_name, xyxy, conf,
                             colors.get(eng_name, (255,255,255)), track_id)

        if roi_polygon is not None:
            cv2.polylines(annotated, [roi_polygon], True, (255, 170, 40), 2, cv2.LINE_AA)
            cv2.putText(annotated, "ROI", tuple(roi_polygon[0] + np.array([6, 18])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 190, 60), 2, cv2.LINE_AA)

        if line_y is not None:
            cs = get_app_settings()
            hh,ww=annotated.shape[:2]
            a=(round(ww*float(cs.get('counting_line_x1',.05))),
               round(hh*float(cs.get('counting_line_y1',cs.get('counting_line_y',.55)))))
            b=(round(ww*float(cs.get('counting_line_x2',.95))),
               round(hh*float(cs.get('counting_line_y2',cs.get('counting_line_y',.55)))))
            cv2.line(annotated, a, b, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(annotated, "VACH DEM (manual ROI)", (max(8,a[0]), max(25,a[1]-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

        total = sum(class_counts.values())
        a_to_b = int(direction_counts.get("A→B", 0))
        b_to_a = int(direction_counts.get("B→A", 0))
        overlay_lines = [
            f"COUNTED: {total}",
            f"A->B: {a_to_b}   B->A: {b_to_a}",
            f"FPS: {live_fps:.1f}",
        ]
        y = 28
        for line in overlay_lines:
            cv2.putText(annotated, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2, cv2.LINE_AA)
            y += 26
        return annotated

    @staticmethod
    def _class_threshold(eng_name: str, user_conf: float, settings: dict) -> float:
        class_conf = float(settings.get("class_conf", {}).get(eng_name, 0.0))
        # Accuracy Pro: confidence trên giao diện là ngưỡng cuối thực sự.
        # Xe nhỏ vẫn có class threshold riêng, nhưng không hiển thị box dưới mức người dùng chọn.
        return max(float(settings["report_min_conf"]), class_conf, user_conf)

    @staticmethod
    def _anpr_priority(frame: np.ndarray, item, plate_tracker) -> tuple[float, float]:
        """Prioritize sharp, large vehicle crops for the limited OCR queue.

        This is a scheduling heuristic, NOT model confidence. Every eligible
        track remains eligible at later intervals; no blurry plate is invented.
        """
        area, tid, _vname, box = item
        rec = plate_tracker.get(tid)
        attempts = int(rec.attempts) if rec is not None else 0
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        # The lower, central region of a vehicle usually contains a plate.
        mid_y = y1 + int((y2-y1) * 0.48)
        left_x = x1 + int((x2-x1) * 0.12)
        right_x = x2 - int((x2-x1) * 0.12)
        crop = frame[mid_y:y2, left_x:right_x]
        sharpness = 0.0
        if crop.size and min(crop.shape[:2]) >= 12:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if max(gray.shape) > 256:
                factor = 256.0 / max(gray.shape)
                gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Fairness first: tracks with fewer attempts have priority.
        # For equal attempts, prefer sharper crops before area; sharpness cap
        # prevents a highly textured truck body dominating indefinitely.
        return (float(attempts), -(min(sharpness, 400.0) * 0.5 + min(float(area) / 1200.0, 160.0)))

    @classmethod
    def _duplicate_tracked_indices(cls, result, threshold: float = 0.91) -> set[int]:
        """Remove only near-identical tracked vehicle boxes before counting.

        Unlike display NMS, this is deliberately very strict: overlapping real
        vehicles and person/rider pairs must be kept. No dedup if IDs absent.
        """
        boxes = getattr(result, "boxes", None)
        if boxes is None or getattr(boxes, "id", None) is None:
            return set()
        names = result.names
        candidates = []
        for idx, box in enumerate(boxes):
            name = names[int(box.cls[0].item())]
            if name not in TRAFFIC_CLASSES:
                continue
            coords = tuple(float(x) for x in box.xyxy[0].tolist())
            conf = float(box.conf[0].item())
            tid = int(boxes.id[idx].item())
            candidates.append((idx, Detection(coords, int(box.cls[0].item()), conf, name), tid))
        candidates.sort(key=lambda rec: rec[1].conf, reverse=True)
        kept = []
        removed: set[int] = set()
        vehicles = {"car", "truck", "bus", "bicycle", "motorcycle"}
        for idx, det, tid in candidates:
            duplicate = False
            for _kidx, other, other_tid in kept:
                same_family = det.eng_name == other.eng_name or (det.eng_name in vehicles and other.eng_name in vehicles)
                if not same_family:
                    continue
                if tid == other_tid:
                    duplicate = True
                    break
                if det.eng_name == "person":
                    continue  # Distinct people may overlap almost completely.
                a = (det.xyxy[2]-det.xyxy[0]) * (det.xyxy[3]-det.xyxy[1])
                b = (other.xyxy[2]-other.xyxy[0]) * (other.xyxy[3]-other.xyxy[1])
                ratio = min(a,b)/max(a,b,1.0)
                if ratio >= 0.85 and cls._iou(det, other) >= threshold:
                    duplicate = True
                    break
            if duplicate:
                removed.add(idx)
            else:
                kept.append((idx, det, tid))
        return removed

    @classmethod
    def _suppress_display_duplicates(
        cls, items: list[tuple[str, float, int, tuple[float, float, float, float]]],
        iou_threshold: float = 0.68,
        containment_threshold: float = 0.86,
    ) -> list[tuple[str, float, int, tuple[float, float, float, float]]] :
        """Loại box gần như trùng nhau giữa các class trước khi vẽ preview.

        Ultralytics NMS thường class-aware, vì vậy cùng một xe đôi khi còn 2 box
        car/bus/truck chồng lên nhau. Chỉ loại overlap rất cao để không làm mất
        hai xe thật đang đứng sát nhau.
        """
        ordered = sorted(items, key=lambda x: float(x[1]), reverse=True)
        kept: list[tuple[str, float, int, tuple[float, float, float, float]]] = []
        for item in ordered:
            eng, conf, tid, box = item
            det = Detection(box, -1, float(conf), eng)
            duplicate = False
            for k_eng, k_conf, k_tid, k_box in kept:
                kdet = Detection(k_box, -1, float(k_conf), k_eng)
                iou = cls._iou(det, kdet)
                iom = cls._intersection_over_min_area(det, kdet)
                if iou < iou_threshold and iom < containment_threshold:
                    continue
                ax1, ay1, ax2, ay2 = box
                bx1, by1, bx2, by2 = k_box
                area_a = max((ax2-ax1)*(ay2-ay1), 1.0)
                area_b = max((bx2-bx1)*(by2-by1), 1.0)
                ratio = area_a / area_b
                # Person and motorcycle may occupy nearly the same image region.
                # Do not suppress valid cross-category objects in the preview.
                vehicle_classes = {"car", "motorcycle", "bus", "truck", "bicycle"}
                same_family = eng == k_eng or (eng in vehicle_classes and k_eng in vehicle_classes)
                if tid == k_tid or (same_family and (iom >= containment_threshold or 0.50 <= ratio <= 2.00)):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(item)
        return kept

    @staticmethod
    def _crossing_direction(prev_y: float, cur_y: float, line_y: float, min_motion: float) -> str | None:
        if abs(cur_y - prev_y) < min_motion:
            return None
        if prev_y < line_y <= cur_y:
            return "A→B"
        if prev_y > line_y >= cur_y:
            return "B→A"
        return None

    def detect_video(
        self,
        video_path: str | Path,
        confidence: float = 0.22,
        progress_callback: Callable[[float], None] | None = None,
        frame_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        stop_callback: Callable[[], bool] | None = None,
        pause_callback: Callable[[], bool] | None = None,
        realtime_playback: bool | None = None,
        roi_enabled: bool | None = None,
        counting_enabled: bool | None = None,
        lane_enabled: bool | None = None,
    ) -> tuple[object | None, dict[str, dict[str, float | int]], str]:
        model = self.load_model()
        settings = get_app_settings()
        runtime = self._runtime_tuning(settings, "video")
        self.last_events = []
        self.last_analytics = {}
        self.last_plates = []
        self.last_helmet_counts = {}
        self.lane_detector.reset()
        self.last_signs = []
        self._last_sign_results = []
        self._sign_sampled_counts.clear()
        self.last_phone_results = []
        self._phone_sampled_flag_count = 0
        self._last_lane_result = None
        path = Path(video_path)
        play_realtime = bool(
            settings["video_realtime_playback"]
            if realtime_playback is None
            else realtime_playback
        )

        # Reset tracker giữa hai video khác nhau để ID không nối nhầm phiên trước.
        try:
            model.predictor = None
        except Exception:
            pass

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError("Không thể mở video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        duration_seconds = total_frames / max(float(fps), 1e-6)
        frame_diag = hypot(width, height)

        use_roi = bool(settings["roi_enabled"] if roi_enabled is None else roi_enabled)
        use_counting = bool(settings["counting_line_enabled"] if counting_enabled is None else counting_enabled)
        roi_polygon = self._roi_polygon(width, height, settings["roi_bounds"]) if use_roi else None
        line_y = int(height * float(settings["counting_line_y"])) if use_counting else None

        output_path = OUTPUT_DIR / f"detected_{path.stem}_{self._timestamp()}.mp4"
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Không thể tạo video kết quả.")

        tracks: dict[int, TrackRecord] = {}
        fallback_max_count: dict[str, int] = defaultdict(int)
        fallback_confidences: dict[str, list[float]] = defaultdict(list)

        # Realtime line counting.
        previous_centers: dict[int, tuple[int, float, float]] = {}
        counted_ids: set[int] = set()
        crossing_counter = SegmentCrossingCounter(
            (width*float(settings.get('counting_line_x1',0.05)),
             height*float(settings.get('counting_line_y1',settings.get('counting_line_y',.55)))),
            (width*float(settings.get('counting_line_x2',.95)),
             height*float(settings.get('counting_line_y2',settings.get('counting_line_y',.55)))),
            band_px=float(settings.get('counting_hysteresis_px',8)),
            stable_frames=int(settings.get('counting_stable_frames',2)),
            min_travel_px=float(settings.get('counting_min_travel_px',15)),
            max_gap_frames=int(settings.get('counting_max_gap_frames',15)),
            min_confidence=float(settings.get('report_min_conf',.25)),
        )
        crossing_events: list[CrossingEvent] = []
        recent_crossings: deque[tuple[int, float, str, str]] = deque(maxlen=300)
        live_class_counts: dict[str, int] = defaultdict(int)
        direction_counts: dict[str, int] = defaultdict(int)
        plate_tracker = PlateTracker()
        anpr_worker = (
            AsyncPlateWorker(self._get_plate_recognizer(), int(settings.get("ocr_workers", 1)), int(settings.get("ocr_max_pending", 2)))
            if bool(settings.get("ocr_async", True)) and settings.get("anpr_enabled", True) and self.runtime_anpr_enabled
            else None
        )
        plate_box_cache: dict[int, tuple[tuple[int,int,int,int], int]] = {}

        # V32: read-only review pipeline; never label a user as an offender.
        occupancy = MotorcycleOccupancyTracker(
            min_consecutive=settings.get("violation_min_consecutive", 3),
            overlap=settings.get("violation_rider_overlap", .32),
        )
        enable_occupancy = bool(settings.get("violation_occupancy_enabled", False))
        enable_helmet = bool(getattr(self, "runtime_helmet_enabled", settings.get("violation_helmet_enabled", False)))
        helmet_detector = None
        if enable_helmet:
            from .config import ROOT_DIR
            helmet_path = Path(settings.get("violation_helmet_model", "models/helmet.pt"))
            if not helmet_path.is_absolute(): helmet_path = ROOT_DIR / helmet_path
            try:
                helmet_detector = OptionalHelmetDetector(helmet_path, settings.get("violation_helmet_conf", .45), self.inference_device,
                    settings.get("violation_helmet_imgsz", 832), show_binary_helmet_candidate=True, show_binary_no_helmet_candidate=True)
            except Exception as exc:
                enable_helmet = False
                helmet_detector = None
                self.last_analytics["helmet_warning"] = f"Model mũ chưa sẵn sàng: {exc}"
        violation_events = []
        helmet_evidence = HelmetEvidenceTracker(settings.get("violation_helmet_min_hits", 3))
        helmet_sample_index = 0
        evidence_dir = OUTPUT_DIR / (output_path.stem + "_minh_chung")
        frame_index = 0
        preview_frame = None
        tracker_conf = max(0.12, min(float(confidence) * 0.85, float(settings["track_detector_conf"])))
        preview_stride = int(settings["preview_stride"])
        smoothed_fps = 0.0

        try:
            while True:
                if stop_callback and stop_callback():
                    break

                # V11: cho phép tạm dừng video mà không đóng VideoCapture/Tracker.
                # Khi tiếp tục, pipeline YOLO + ANPR chạy tiếp đúng frame kế tiếp.
                while pause_callback and pause_callback():
                    if stop_callback and stop_callback():
                        break
                    time.sleep(0.04)
                if stop_callback and stop_callback():
                    break

                frame_cycle_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break

                infer_frame = self._mask_to_roi(frame, roi_polygon) if roi_polygon is not None else frame
                t0 = time.perf_counter()
                result = model.track(
                    infer_frame,
                    persist=True,
                    conf=tracker_conf,
                    iou=float(settings["iou"]),
                    imgsz=int(runtime["infer_size"]),
                    max_det=int(settings["max_det"]),
                    classes=self.class_ids,
                    tracker=str(settings["tracker"]),
                    agnostic_nms=bool(settings["agnostic_nms"]),
                    device=self.inference_device,
                    half=self.use_half,
                    verbose=False,
                )[0]
                elapsed = max(time.perf_counter() - t0, 1e-6)
                instant_fps = 1.0 / elapsed
                smoothed_fps = instant_fps if smoothed_fps <= 0 else smoothed_fps * 0.85 + instant_fps * 0.15

                frame_counts: dict[str, int] = defaultdict(int)
                current_vehicle_boxes: dict[int, tuple[float,float,float,float]] = {}
                current_plate_boxes: dict[int, tuple[int,int,int,int]] = {}
                anpr_candidates: list[tuple[float,int,str,tuple[float,float,float,float]]] = []
                display_detections: list[tuple[str, float, int, tuple[float,float,float,float]]] = []
                if result.boxes is not None:
                    names = result.names
                    ids = result.boxes.id
                    duplicate_indices = (self._duplicate_tracked_indices(result)
                                         if bool(settings.get("smart_track_dedup_enabled", True)) else set())
                    for idx, box in enumerate(result.boxes):
                        if idx in duplicate_indices:
                            continue
                        cls_id = int(box.cls[0].item())
                        eng_name = names[cls_id]
                        if eng_name not in TRAFFIC_CLASSES:
                            continue
                        conf = float(box.conf[0].item())
                        threshold = self._class_threshold(eng_name, float(confidence), settings)
                        if conf < threshold:
                            continue

                        vn_name = TRAFFIC_CLASSES[eng_name]
                        frame_counts[vn_name] += 1
                        fallback_confidences[vn_name].append(conf)

                        if ids is None:
                            continue

                        track_id = int(ids[idx].item())
                        xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                        self._record_track(tracks, track_id, frame_index, vn_name, conf, xyxy)
                        display_eng = eng_name
                        rec = tracks.get(track_id)
                        if rec is not None and rec.hits >= int(settings.get("stable_class_hits", 3)):
                            display_eng = next(
                                (e for e, vn in TRAFFIC_CLASSES.items() if vn == rec.stable_class),
                                eng_name,
                            )
                        display_detections.append((display_eng, conf, track_id, xyxy))
                        if eng_name in {"car","motorcycle","bus","truck"}:
                            current_vehicle_boxes[track_id] = xyxy
                            area = max((xyxy[2]-xyxy[0])*(xyxy[3]-xyxy[1]), 1.0)
                            anpr_candidates.append((area, track_id, vn_name, xyxy))

                        x1, y1, x2, y2 = xyxy
                        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                        if use_counting and line_y is not None and eng_name != 'person':
                            event = crossing_counter.update(
                                track_id, vn_name, xyxy, frame_index, conf,
                                anchor='bottom_center',
                            )
                            if event is not None:
                                crossing_events.append(CrossingEvent(
                                    track_id=track_id, class_name=vn_name,
                                    direction=event.direction, frame_index=frame_index,
                                    confidence=conf, x=event.x,
                                ))
                                live_class_counts[vn_name] += 1
                                direction_counts[event.direction] += 1

                # V32: cross-frame motorcycle occupancy, conservative person-to-bike association.
                if enable_occupancy:
                    from .config import ROOT_DIR
                    persons = {tid:xyxy for name,conf,tid,xyxy in display_detections if name == "person"}
                    motorcycles = {tid:xyxy for name,conf,tid,xyxy in display_detections if name == "motorcycle"}
                    before = len(occupancy.events)
                    occupancy.update(frame_index, motorcycles, persons)
                    for event in occupancy.events[before:]:
                        # Persist a real frame; if write fails, don't invent evidence path.
                        evidence_dir.mkdir(parents=True, exist_ok=True)
                        candidate = evidence_dir / f"motorcycle_{event['track_id']}_frame_{frame_index}.jpg"
                        if cv2.imwrite(str(candidate), frame):
                            event["evidence_image"] = str(candidate)
                        violation_events.append(event)
                helmet_frame_labels = {}
                helmet_unknown_people = {}
                if helmet_detector is not None and (frame_index % int(settings.get("violation_helmet_stride", 10)) == 0
                    or (self.runtime_phone_enabled and frame_index % int(settings.get("phone_use_stride", 8)) == 0)):
                    # Only link helmet observations to a tracked motorcycle when there is a
                    # confidently associated person. 'no helmet' is a review flag, not a verdict.
                    from .violation_engine import associate_riders
                    persons = {tid:xyxy for name,conf,tid,xyxy in display_detections if name == "person"}
                    motorcycles = {tid:xyxy for name,conf,tid,xyxy in display_detections if name == "motorcycle"}
                    linked = associate_riders(motorcycles, persons)
                    helmet_sample_index += 1
                    rider_boxes = {pid:persons[pid] for pids in linked.values() for pid in pids if pid in persons}
                    try:
                        helmet_detected = helmet_detector.predict(frame, rider_boxes)
                    except Exception as exc:
                        helmet_detected = []
                        helmet_detector = None  # Disable optional model after a failure.
                        self.last_analytics["helmet_warning"] = f"Lỗi suy luận model mũ: {exc}"
                    helmet_frame_labels = resolve_helmet_heads(persons, helmet_detected)
                    helmet_frame_labels = {pid:obs for pid,obs in helmet_frame_labels.items() if pid in rider_boxes}
                    helmet_unknown_people = {pid: box for pid,box in rider_boxes.items() if pid not in helmet_frame_labels}
                    observations, best_conf = aggregate_helmet_observations(linked, persons, list(helmet_frame_labels.values()))
                    for mid in helmet_evidence.update(helmet_sample_index, observations):
                        evidence_dir.mkdir(parents=True, exist_ok=True)
                        candidate=evidence_dir/f"helmet_{mid}_frame_{frame_index}.jpg"
                        item={'type':'no_helmet_review','label':'Nghi vấn không đội mũ - cần xác minh',
                              'track_id':mid,'frame_index':frame_index,'status':'can_xac_minh',
                              'method':'dedicated helmet YOLO + temporal confirmation + person-to-bike ROI',
                              'confidence':best_conf.get(mid,0.0)}
                        if cv2.imwrite(str(candidate), frame):item['evidence_image']=str(candidate)
                        violation_events.append(item)

                # OCR V11: thu kết quả từ thread nền ở mọi frame, chỉ gửi job mới theo interval.
                if anpr_worker is not None:
                    self._collect_async_plates(anpr_worker, plate_tracker, plate_box_cache)
                if settings.get("anpr_enabled", True) and self.runtime_anpr_enabled and frame_index % int(runtime["anpr_interval"]) == 0:
                    anpr_candidates = [item for item in anpr_candidates if plate_tracker.should_read(item[1], frame_index, int(settings["anpr_interval"]), int(settings["anpr_max_reads_per_track"])) and (anpr_worker is None or not anpr_worker.is_pending(item[1]))]
                    # V46: fair multi-vehicle OCR scheduling on BOTH video/camera.
                    # Do not permanently favor the largest car in a crowded frame.
                    # Async submissions that find a full queue never spend budget.
                    quality = (lambda item: self._anpr_priority(frame, item, plate_tracker)) if bool(
                        settings.get("smart_anpr_priority_enabled", True)) else None
                    selected_ocr = choose_video_ocr_candidates(
                        anpr_candidates, plate_tracker, frame_index,
                        int(runtime["anpr_max_vehicles"]), quality_key=quality,
                    )
                    for _, tid, vtype, vbox in selected_ocr:
                        if anpr_worker is not None:
                            self._schedule_plate_async(anpr_worker, frame, tid, vtype, vbox, frame_index, plate_tracker, settings)
                        else:
                            pb = self._maybe_read_plate(frame, tid, vtype, vbox, frame_index, plate_tracker, settings)
                            if pb is not None:
                                plate_box_cache[tid] = (pb, frame_index)
                current_plate_boxes = {tid: plate_box_cache[tid] for tid in current_vehicle_boxes if tid in plate_box_cache}

                for name, count in frame_counts.items():
                    fallback_max_count[name] = max(fallback_max_count[name], count)

                # V33: bảng số lượng đang hiện trên video luôn là track đã ổn định,
                # KHÔNG được đổi sang số lượt vượt vạch khi bật counting_line.
                # Lượt vượt vạch vẫn lưu riêng trong direction_counts/crossing_events.
                live_counts_for_overlay = defaultdict(int)
                for rec in tracks.values():
                    if rec.hits >= int(settings["min_track_hits"]) and rec.stable_class:
                        live_counts_for_overlay[rec.stable_class] += 1
                live_counts_for_overlay = dict(live_counts_for_overlay)

                display_detections = self._suppress_display_duplicates(
                    display_detections,
                    float(settings.get("display_duplicate_iou", 0.68)),
                    float(settings.get("display_containment", 0.86)),
                )
                annotated = self._draw_tracking_frame(
                    frame,
                    display_detections,
                    roi_polygon,
                    line_y,
                    live_counts_for_overlay,
                    dict(direction_counts),
                    smoothed_fps,
                )
                # Only show labels from this sampled frame, never stale boxes.
                for item in helmet_frame_labels.values():
                    x1,y1,x2,y2=map(int,item['xyxy'])
                    state=item['type']
                    title, _, color = headwear_display_label(
                        state, tentative=bool(item.get('tentative', False))
                    )
                    cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
                    render_label(annotated, f"{title} {item['confidence']:.0%}",x1,y1,color)
                for box in helmet_unknown_people.values():
                    render_label(annotated, "Chưa rõ đội nón", int(box[0]), int(box[1]+.20*(box[3]-box[1])), (140,140,140))
                lane_meta = {"lane_enabled": False}
                if self.runtime_lane_enabled and (bool(settings.get("lane_detection_enabled", True)) if lane_enabled is None else bool(lane_enabled)):
                    annotated, lane_meta = self._apply_lane_overlay(annotated, True, refresh=(frame_index % int(settings.get("lane_frame_stride", 3)) == 0), inference_frame=frame, exclude_boxes=[box for _,_,_,box in display_detections], vehicle_boxes=[box for eng,_,_,box in display_detections if eng != "person"])
                annotated = self._draw_plate_tracks(
                    annotated,
                    current_vehicle_boxes,
                    plate_tracker,
                    current_plate_boxes,
                    frame_index=frame_index,
                    ttl_frames=int(settings.get("anpr_plate_box_ttl", 4)),
                )
                annotated = self._apply_phone_overlay(
                    annotated, frame_index=frame_index, inference_frame=frame,
                    people={int(tid): box for name, _, tid, box in display_detections if name == "person"},
                    motorcycles={int(tid): box for name, _, tid, box in display_detections
                                 if name in {"motorcycle", "bicycle"}},
                    headwear=helmet_frame_labels,
                )
                writer.write(annotated)
                preview_frame = annotated

                frame_index += 1
                progress = min(frame_index / total_frames, 1.0)
                analytics = {
                    "frame": frame_index,
                    "total_frames": total_frames,
                    "progress": progress,
                    "fps": smoothed_fps,
                    "source_fps": float(fps),
                    "video_time_seconds": frame_index / max(float(fps), 1e-6),
                    "duration_seconds": duration_seconds,
                    "class_counts": live_counts_for_overlay,
                    "direction_counts": dict(direction_counts),
                    "total_counted": sum(live_counts_for_overlay.values()),
                    "roi_enabled": use_roi,
                    "counting_enabled": use_counting,
                    "plates": plate_tracker.live_records(),
                    "phone_use_observations": list(self.last_phone_results),
                    "phone_diagnostics": dict(getattr(self.phone_detector, "last_diagnostics", {})) if self.runtime_phone_enabled else {},
                    "suspected_events_count": len(violation_events),
                    **lane_meta,
                }

                if progress_callback:
                    progress_callback(progress)

                # Video phải HIỂN THỊ trong giao diện ngay trong lúc YOLO đang xử lý.
                if frame_callback and bool(settings["live_preview"]):
                    if frame_index % preview_stride == 0:
                        frame_callback(annotated.copy(), analytics.copy())

                # Nếu máy xử lý nhanh hơn FPS video gốc, chờ để hình phát đúng nhịp
                # thay vì "xử lý vụt qua" rồi chỉ hiện frame cuối.
                if play_realtime:
                    max_preview_fps = float(settings["video_preview_max_fps"])
                    target_fps = max(1.0, min(float(fps), max_preview_fps))
                    target_interval = 1.0 / target_fps
                    used = time.perf_counter() - frame_cycle_start
                    if used < target_interval:
                        time.sleep(target_interval - used)
        finally:
            cap.release()
            writer.release()

        if anpr_worker is not None:
            anpr_worker.close(wait=True)
            self._collect_async_plates(anpr_worker, plate_tracker, plate_box_cache)

        min_hits = int(settings["min_track_hits"])
        stable_records = [
            record for record in tracks.values()
            if record.hits >= min_hits
            and record.stable_class
        ]

        # Lọc confidence theo class ổn định.
        stable_records = [
            record for record in stable_records
            if record.avg_conf >= max(
                float(settings["report_min_conf"]),
                float(settings.get("class_conf", {}).get(
                    next((eng for eng, vn in TRAFFIC_CLASSES.items() if vn == record.stable_class), "car"),
                    0.0,
                )),
                float(confidence) * 0.80,
            )
        ]

        if settings["merge_tracklets"]:
            stable_records = self._merge_tracklets(
                stable_records,
                frame_diag=frame_diag,
                max_gap=int(settings["track_merge_gap"]),
                max_distance_ratio=float(settings["track_merge_distance"]),
            )

        # Cập nhật class của event bằng nhãn ổn định của track sau toàn bộ video.
        stable_by_id = {record.track_id: record for record in tracks.values() if record.stable_class}
        corrected_events: list[CrossingEvent] = []
        for event in crossing_events:
            record = stable_by_id.get(event.track_id)
            if record is not None:
                event.class_name = record.stable_class
                event.confidence = max(event.confidence, record.avg_conf)
            corrected_events.append(event)

        # V31: the video classification report always uses stable tracks.
        # Crossing events are a separate metric; never replace class totals with them.
        # Without valid tracks, use a clearly named concurrent-object estimate.
        final_confidences: dict[str, list[float]] = defaultdict(list)
        for record in stable_records:
            final_confidences[record.stable_class].append(record.avg_conf)

        method = "unique_tracks" if final_confidences else "max_concurrent_fallback"
        final_summary: dict[str, dict[str, float | int]] = {}
        if final_confidences:
            for name, confs in final_confidences.items():
                final_summary[name] = {
                    "count": len(confs),
                    "avg_conf": sum(confs) / len(confs),
                }
        else:
            # Short clips without stable tracks: explicitly an estimate, not unique vehicles.
            for name, count in fallback_max_count.items():
                confs = fallback_confidences[name]
                final_summary[name] = {
                    "count": count,
                    "avg_conf": sum(confs) / len(confs) if confs else 0.0,
                }

        final_direction_counts: dict[str, int] = defaultdict(int)
        for event in corrected_events:
            final_direction_counts[event.direction] += 1

        self.last_events = [event.as_dict() for event in corrected_events]
        self.last_plates = plate_tracker.final_records()
        self.last_analytics = {
            "method": method,
            "total_counted": sum(int(v["count"]) for v in final_summary.values()),
            "direction_counts": dict(final_direction_counts),
            "roi_enabled": use_roi,
            "counting_enabled": use_counting,
            "processed_frames": frame_index,
            "video_fps": fps,
            "duration_seconds": duration_seconds,
            "processed_seconds": frame_index / max(float(fps), 1e-6),
            "inference_fps": smoothed_fps,
            "crossing_events_count": len(corrected_events),
            "crossing_by_class": dict(__import__("collections").Counter(e.class_name for e in corrected_events)),
            "stopped_early": bool(stop_callback and stop_callback()),
            "compute_device": self.device_label,
            "suspected_events_count": len(violation_events),
            "suspected_events": list(violation_events),
            "ocr_async": bool(settings.get("ocr_async", True)),
            "phone_use_sampled_flags": int(self._phone_sampled_flag_count),
            "phone_use_observations": list(self.last_phone_results),
                    "phone_diagnostics": dict(getattr(self.phone_detector, "last_diagnostics", {})) if self.runtime_phone_enabled else {},
        }

        # Save review-only findings independently of SQL availability.
        try:
            ev_json, ev_csv = export_review_events(output_path, violation_events)
            self.last_analytics["suspected_events_json"] = str(ev_json)
            self.last_analytics["suspected_events_csv"] = str(ev_csv)
        except Exception as exc:
            self.last_analytics["suspected_events_export_error"] = str(exc)

        # Export an auditable per-video table even if SQL Server is unavailable.
        # A report export failure must not discard a successfully processed video.
        try:
            track_rows = [
                {"track_id": int(rec.track_id), "class_name": rec.stable_class,
                 "frames_seen": int(rec.hits), "first_frame": int(rec.first_frame),
                 "last_frame": int(rec.last_frame), "avg_confidence": round(rec.avg_conf, 4)}
                for rec in stable_records
            ]
            json_report, csv_report, excel_report = write_video_session_report(
                output_path, path, final_summary, self.last_events, self.last_analytics,
                track_rows, self.last_plates
            )
            self.last_analytics["video_report_json"] = str(json_report)
            self.last_analytics["video_report_csv"] = str(csv_report)
            self.last_analytics["video_report_excel"] = str(excel_report)
        except Exception as exc:
            self.last_analytics["video_report_error"] = str(exc)

        if frame_callback and preview_frame is not None:
            frame_callback(preview_frame.copy(), {
                **self.last_analytics,
                "class_counts": {k: int(v["count"]) for k, v in final_summary.items()},
                "fps": smoothed_fps,
                "frame": frame_index,
                "total_frames": total_frames,
                "progress": min(frame_index / max(total_frames, 1), 1.0),
                "source_fps": float(fps),
                "video_time_seconds": frame_index / max(float(fps), 1e-6),
                "duration_seconds": duration_seconds,
            })

        return preview_frame, final_summary, str(output_path)

    def detect_camera(
        self,
        camera_index: int = 0,
        confidence: float = 0.22,
        frame_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        stop_callback: Callable[[], bool] | None = None,
        roi_enabled: bool | None = None,
        counting_enabled: bool | None = None,
        lane_enabled: bool | None = None,
    ) -> tuple[object | None, dict[str, dict[str, float | int]], str]:
        """Nhận diện realtime trực tiếp từ camera máy tính/webcam."""
        model = self.load_model()
        settings = get_app_settings()
        runtime = self._runtime_tuning(settings, "camera")
        self.last_events = []
        self.last_analytics = {}
        self.last_plates = []
        self.last_helmet_counts = {}
        self.lane_detector.reset()
        self.last_signs = []
        self._last_sign_results = []
        self._sign_sampled_counts.clear()
        self.last_phone_results = []
        self._phone_sampled_flag_count = 0
        self._last_lane_result = None

        try:
            model.predictor = None
        except Exception:
            pass

        camera_index = int(camera_index)

        # Windows: ưu tiên DirectShow; nếu không được thì fallback backend mặc định.
        cap = cv2.VideoCapture(camera_index, getattr(cv2, "CAP_DSHOW", 700))
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            raise RuntimeError(
                f"Không thể mở Camera {camera_index}. "
                "Hãy đóng Zoom/Teams/OBS/Camera nếu đang dùng webcam hoặc thử camera_index = 1."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(settings["camera_width"]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(settings["camera_height"]))
        cap.set(cv2.CAP_PROP_FPS, int(settings["camera_fps"]))

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            raise RuntimeError(
                f"Camera {camera_index} đã mở nhưng không đọc được hình ảnh. "
                "Hãy kiểm tra quyền Camera trong Windows."
            )

        height, width = first_frame.shape[:2]
        capture_fps = float(cap.get(cv2.CAP_PROP_FPS) or settings["camera_fps"])
        if capture_fps <= 0:
            capture_fps = float(settings["camera_fps"])
        output_fps = max(5.0, min(capture_fps, 20.0))
        frame_diag = hypot(width, height)

        use_roi = bool(settings["roi_enabled"] if roi_enabled is None else roi_enabled)
        use_counting = bool(
            settings["counting_line_enabled"] if counting_enabled is None else counting_enabled
        )
        roi_polygon = (
            self._roi_polygon(width, height, settings["roi_bounds"])
            if use_roi else None
        )
        line_y = (
            int(height * float(settings["counting_line_y"]))
            if use_counting else None
        )

        output_path = OUTPUT_DIR / f"camera_{camera_index}_{self._timestamp()}.mp4"
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Không thể tạo video kết quả từ camera.")

        tracks: dict[int, TrackRecord] = {}
        fallback_max_count: dict[str, int] = defaultdict(int)
        fallback_confidences: dict[str, list[float]] = defaultdict(list)

        previous_centers: dict[int, tuple[int, float, float]] = {}
        counted_ids: set[int] = set()
        crossing_counter = SegmentCrossingCounter(
            (width*float(settings.get('counting_line_x1',0.05)),
             height*float(settings.get('counting_line_y1',settings.get('counting_line_y',.55)))),
            (width*float(settings.get('counting_line_x2',.95)),
             height*float(settings.get('counting_line_y2',settings.get('counting_line_y',.55)))),
            band_px=float(settings.get('counting_hysteresis_px',8)),
            stable_frames=int(settings.get('counting_stable_frames',2)),
            min_travel_px=float(settings.get('counting_min_travel_px',15)),
            max_gap_frames=int(settings.get('counting_max_gap_frames',15)),
            min_confidence=float(settings.get('report_min_conf',.25)),
        )
        crossing_events: list[CrossingEvent] = []
        recent_crossings: deque[tuple[int, float, str, str]] = deque(maxlen=300)
        live_class_counts: dict[str, int] = defaultdict(int)
        direction_counts: dict[str, int] = defaultdict(int)
        plate_tracker = PlateTracker()
        anpr_worker = (
            AsyncPlateWorker(self._get_plate_recognizer(), int(settings.get("ocr_workers", 1)), int(settings.get("ocr_max_pending", 2)))
            if bool(settings.get("ocr_async", True)) and settings.get("anpr_enabled", True) and self.runtime_anpr_enabled
            else None
        )
        plate_box_cache: dict[int, tuple[tuple[int,int,int,int], int]] = {}

        frame_index = 0
        preview_frame = None
        tracker_conf = max(
            0.12,
            min(float(confidence) * 0.85, float(settings["track_detector_conf"]))
        )
        preview_stride = int(settings["preview_stride"])
        smoothed_fps = 0.0
        pending_frame = first_frame

        try:
            while True:
                if stop_callback and stop_callback():
                    break

                if pending_frame is not None:
                    frame = pending_frame
                    pending_frame = None
                else:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break

                infer_frame = (
                    self._mask_to_roi(frame, roi_polygon)
                    if roi_polygon is not None else frame
                )

                t0 = time.perf_counter()
                result = model.track(
                    infer_frame,
                    persist=True,
                    conf=tracker_conf,
                    iou=float(settings["iou"]),
                    imgsz=int(runtime["infer_size"]),
                    max_det=int(settings["max_det"]),
                    classes=self.class_ids,
                    tracker=str(settings["tracker"]),
                    agnostic_nms=bool(settings["agnostic_nms"]),
                    device=self.inference_device,
                    half=self.use_half,
                    verbose=False,
                )[0]
                elapsed = max(time.perf_counter() - t0, 1e-6)
                instant_fps = 1.0 / elapsed
                smoothed_fps = (
                    instant_fps if smoothed_fps <= 0
                    else smoothed_fps * 0.85 + instant_fps * 0.15
                )

                frame_counts: dict[str, int] = defaultdict(int)
                current_vehicle_boxes: dict[int, tuple[float,float,float,float]] = {}
                current_plate_boxes: dict[int, tuple[int,int,int,int]] = {}
                anpr_candidates: list[tuple[float,int,str,tuple[float,float,float,float]]] = []
                display_detections: list[tuple[str, float, int, tuple[float,float,float,float]]] = []

                if result.boxes is not None:
                    names = result.names
                    ids = result.boxes.id
                    duplicate_indices = (self._duplicate_tracked_indices(result)
                                         if bool(settings.get("smart_track_dedup_enabled", True)) else set())

                    for idx, box in enumerate(result.boxes):
                        if idx in duplicate_indices:
                            continue
                        cls_id = int(box.cls[0].item())
                        eng_name = names[cls_id]
                        if eng_name not in TRAFFIC_CLASSES:
                            continue

                        conf = float(box.conf[0].item())
                        threshold = self._class_threshold(
                            eng_name, float(confidence), settings
                        )
                        if conf < threshold:
                            continue

                        vn_name = TRAFFIC_CLASSES[eng_name]
                        frame_counts[vn_name] += 1
                        fallback_confidences[vn_name].append(conf)

                        if ids is None:
                            continue

                        track_id = int(ids[idx].item())
                        xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                        self._record_track(
                            tracks, track_id, frame_index, vn_name, conf, xyxy
                        )
                        display_eng = eng_name
                        rec = tracks.get(track_id)
                        if rec is not None and rec.hits >= int(settings.get("stable_class_hits", 3)):
                            display_eng = next(
                                (e for e, vn in TRAFFIC_CLASSES.items() if vn == rec.stable_class),
                                eng_name,
                            )
                        display_detections.append((display_eng, conf, track_id, xyxy))
                        if eng_name in {"car","motorcycle","bus","truck"}:
                            current_vehicle_boxes[track_id] = xyxy
                            area = max((xyxy[2]-xyxy[0])*(xyxy[3]-xyxy[1]), 1.0)
                            anpr_candidates.append((area, track_id, vn_name, xyxy))

                        x1, y1, x2, y2 = xyxy
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0

                        if use_counting and line_y is not None and eng_name != 'person':
                            event = crossing_counter.update(
                                track_id, vn_name, xyxy, frame_index, conf,
                                anchor='bottom_center',
                            )
                            if event is not None:
                                crossing_events.append(CrossingEvent(
                                    track_id=track_id, class_name=vn_name,
                                    direction=event.direction, frame_index=frame_index,
                                    confidence=conf, x=event.x,
                                ))
                                live_class_counts[vn_name] += 1
                                direction_counts[event.direction] += 1

                if anpr_worker is not None:
                    self._collect_async_plates(anpr_worker, plate_tracker, plate_box_cache)
                if settings.get("anpr_enabled", True) and self.runtime_anpr_enabled and frame_index % int(runtime["anpr_interval"]) == 0:
                    anpr_candidates = [item for item in anpr_candidates if plate_tracker.should_read(item[1], frame_index, int(settings["anpr_interval"]), int(settings["anpr_max_reads_per_track"])) and (anpr_worker is None or not anpr_worker.is_pending(item[1]))]
                    # V46: fair multi-vehicle OCR scheduling on BOTH video/camera.
                    # Do not permanently favor the largest car in a crowded frame.
                    # Async submissions that find a full queue never spend budget.
                    quality = (lambda item: self._anpr_priority(frame, item, plate_tracker)) if bool(
                        settings.get("smart_anpr_priority_enabled", True)) else None
                    selected_ocr = choose_video_ocr_candidates(
                        anpr_candidates, plate_tracker, frame_index,
                        int(runtime["anpr_max_vehicles"]), quality_key=quality,
                    )
                    for _, tid, vtype, vbox in selected_ocr:
                        if anpr_worker is not None:
                            self._schedule_plate_async(anpr_worker, frame, tid, vtype, vbox, frame_index, plate_tracker, settings)
                        else:
                            pb = self._maybe_read_plate(frame, tid, vtype, vbox, frame_index, plate_tracker, settings)
                            if pb is not None:
                                plate_box_cache[tid] = (pb, frame_index)
                current_plate_boxes = {tid: plate_box_cache[tid] for tid in current_vehicle_boxes if tid in plate_box_cache}

                for name, count in frame_counts.items():
                    fallback_max_count[name] = max(
                        fallback_max_count[name], count
                    )

                live_counts_for_overlay = dict(live_class_counts)
                if not use_counting:
                    current_unique: dict[str, int] = defaultdict(int)
                    for rec in tracks.values():
                        if rec.hits >= int(settings["min_track_hits"]):
                            current_unique[rec.stable_class] += 1
                    live_counts_for_overlay = dict(current_unique)

                display_detections = self._suppress_display_duplicates(
                    display_detections,
                    float(settings.get("display_duplicate_iou", 0.68)),
                    float(settings.get("display_containment", 0.86)),
                )
                annotated = self._draw_tracking_frame(
                    frame,
                    display_detections,
                    roi_polygon,
                    line_y,
                    live_counts_for_overlay,
                    dict(direction_counts),
                    smoothed_fps,
                )
                lane_meta = {"lane_enabled": False}
                if self.runtime_lane_enabled and (bool(settings.get("lane_detection_enabled", True)) if lane_enabled is None else bool(lane_enabled)):
                    annotated, lane_meta = self._apply_lane_overlay(annotated, True, refresh=(frame_index % int(settings.get("lane_frame_stride", 3)) == 0), inference_frame=frame, exclude_boxes=[box for _,_,_,box in display_detections], vehicle_boxes=[box for eng,_,_,box in display_detections if eng != "person"])
                annotated = self._draw_plate_tracks(
                    annotated,
                    current_vehicle_boxes,
                    plate_tracker,
                    current_plate_boxes,
                    frame_index=frame_index,
                    ttl_frames=int(settings.get("anpr_plate_box_ttl", 4)),
                )

                annotated = self._apply_phone_overlay(
                    annotated, frame_index=frame_index, inference_frame=frame,
                    people={int(tid): box for name, _, tid, box in display_detections if name == "person"},
                    motorcycles={int(tid): box for name, _, tid, box in display_detections
                                 if name in {"motorcycle", "bicycle"}},
                )

                cv2.putText(
                    annotated,
                    f"CAMERA {camera_index} - LIVE",
                    (18, max(30, height - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (0, 255, 170),
                    2,
                    cv2.LINE_AA,
                )

                writer.write(annotated)
                preview_frame = annotated
                frame_index += 1

                analytics = {
                    "frame": frame_index,
                    "total_frames": 0,
                    "progress": 0.0,
                    "fps": smoothed_fps,
                    "class_counts": live_counts_for_overlay,
                    "direction_counts": dict(direction_counts),
                    "total_counted": sum(live_counts_for_overlay.values()),
                    "roi_enabled": use_roi,
                    "counting_enabled": use_counting,
                    "source": "camera",
                    "camera_index": camera_index,
                    "plates": plate_tracker.live_records(),
                    "phone_use_observations": list(self.last_phone_results),
                    "phone_diagnostics": dict(getattr(self.phone_detector, "last_diagnostics", {})) if self.runtime_phone_enabled else {},
                    **lane_meta,
                }

                # Camera luôn đẩy frame YOLO về khung Kết quả nhận diện.
                if frame_callback and bool(settings["live_preview"]):
                    frame_callback(annotated.copy(), analytics.copy())
        finally:
            cap.release()
            writer.release()

        if anpr_worker is not None:
            anpr_worker.close(wait=True)
            self._collect_async_plates(anpr_worker, plate_tracker, plate_box_cache)

        min_hits = int(settings["min_track_hits"])
        stable_records = [
            record for record in tracks.values()
            if record.hits >= min_hits and record.stable_class
        ]

        stable_records = [
            record for record in stable_records
            if record.avg_conf >= max(
                float(settings["report_min_conf"]),
                float(
                    settings.get("class_conf", {}).get(
                        next(
                            (
                                eng for eng, vn in TRAFFIC_CLASSES.items()
                                if vn == record.stable_class
                            ),
                            "car",
                        ),
                        0.0,
                    )
                ),
                float(confidence) * 0.80,
            )
        ]

        if settings["merge_tracklets"]:
            stable_records = self._merge_tracklets(
                stable_records,
                frame_diag=frame_diag,
                max_gap=int(settings["track_merge_gap"]),
                max_distance_ratio=float(settings["track_merge_distance"]),
            )

        stable_by_id = {
            record.track_id: record
            for record in tracks.values()
            if record.stable_class
        }

        corrected_events: list[CrossingEvent] = []
        for event in crossing_events:
            record = stable_by_id.get(event.track_id)
            if record is not None:
                event.class_name = record.stable_class
                event.confidence = max(event.confidence, record.avg_conf)
            corrected_events.append(event)

        final_confidences: dict[str, list[float]] = defaultdict(list)
        method = "camera_unique_tracks"

        if use_counting and corrected_events:
            method = "camera_line_crossing"
            for event in corrected_events:
                final_confidences[event.class_name].append(event.confidence)
        else:
            for record in stable_records:
                final_confidences[record.stable_class].append(record.avg_conf)

        final_summary: dict[str, dict[str, float | int]] = {}
        if final_confidences:
            for name, confs in final_confidences.items():
                final_summary[name] = {
                    "count": len(confs),
                    "avg_conf": sum(confs) / len(confs) if confs else 0.0,
                }
        else:
            method = "camera_concurrent_fallback"
            for name, count in fallback_max_count.items():
                confs = fallback_confidences[name]
                final_summary[name] = {
                    "count": count,
                    "avg_conf": sum(confs) / len(confs) if confs else 0.0,
                }

        final_direction_counts: dict[str, int] = defaultdict(int)
        for event in corrected_events:
            final_direction_counts[event.direction] += 1

        self.last_events = [event.as_dict() for event in corrected_events]
        self.last_plates = plate_tracker.final_records()
        self.last_analytics = {
            "method": method,
            "total_counted": sum(
                int(v["count"]) for v in final_summary.values()
            ),
            "direction_counts": dict(final_direction_counts),
            "roi_enabled": use_roi,
            "counting_enabled": use_counting,
            "processed_frames": frame_index,
            "video_fps": capture_fps,
            "inference_fps": smoothed_fps,
            "source": "camera",
            "camera_index": camera_index,
            "compute_device": self.device_label,
            "ocr_async": bool(settings.get("ocr_async", True)),
            "phone_use_sampled_flags": int(self._phone_sampled_flag_count),
            "phone_use_observations": list(self.last_phone_results),
                    "phone_diagnostics": dict(getattr(self.phone_detector, "last_diagnostics", {})) if self.runtime_phone_enabled else {},
        }

        if frame_callback and preview_frame is not None:
            frame_callback(
                preview_frame.copy(),
                {
                    **self.last_analytics,
                    "class_counts": {
                        k: int(v["count"]) for k, v in final_summary.items()
                    },
                    "fps": smoothed_fps,
                    "frame": frame_index,
                    "total_frames": 0,
                    "progress": 1.0,
                },
            )

        return preview_frame, final_summary, str(output_path)

