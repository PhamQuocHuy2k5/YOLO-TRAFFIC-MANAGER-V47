from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import re
import shutil
import urllib.request

import cv2
import numpy as np
from ultralytics import YOLO

from .config import ROOT_DIR, get_app_settings
from .multi_plate import match_plates_to_vehicles


MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLATE_MODEL_PATH = MODELS_DIR / "license_plate_detector.pt"
SR_MODEL_PATH = MODELS_DIR / "FSRCNN_x3.pb"
SR_MODEL_URL = "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x3.pb"


@dataclass
class PlateObservation:
    text: str
    plate_color: str
    plate_category: str
    plate_confidence: float
    ocr_confidence: float
    plate_box: tuple[int, int, int, int] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "plate_text": self.text,
            "plate_color": self.plate_color,
            "plate_category": self.plate_category,
            "plate_confidence": self.plate_confidence,
            "ocr_confidence": self.ocr_confidence,
        }


@dataclass
class PlateTrackRecord:
    track_id: int
    vehicle_type: str
    text_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    text_hits: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    color_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    color_hits: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    category_scores: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    best_observation: PlateObservation | None = None
    observations_by_text: dict[str, PlateObservation] = field(default_factory=dict)
    reads: int = 0
    attempts: int = 0
    last_frame: int = -10_000

    def mark_attempt(self, frame_index: int) -> None:
        self.attempts += 1
        self.last_frame = frame_index

    def add(self, observation: PlateObservation, frame_index: int) -> None:
        self.reads += 1
        self.last_frame = frame_index
        weight = max(observation.ocr_confidence, 0.05) * max(observation.plate_confidence, 0.05)
        if observation.text:
            self.text_scores[observation.text] += weight
            self.text_hits[observation.text] += 1
            compact = re.sub(r"[^A-Z0-9]", "", observation.text.upper())
            previous = self.observations_by_text.get(compact)
            if previous is None or weight > previous.ocr_confidence * previous.plate_confidence:
                self.observations_by_text[compact] = observation
        self.color_scores[observation.plate_color] += max(observation.plate_confidence, 0.10)
        if observation.plate_color not in {"Không xác định", "", None}:
            self.color_hits[observation.plate_color] += 1
        self.category_scores[observation.plate_category] += max(observation.plate_confidence, 0.10)
        if self.best_observation is None or weight > (
            self.best_observation.ocr_confidence * self.best_observation.plate_confidence
        ):
            self.best_observation = observation

    @property
    def stable_text(self) -> str:
        """Return a plate actually observed, never a synthetic character-vote plate.

        Per-character voting can assemble a plausible but never-seen identity.
        Prefer an observed valid candidate, weighted by OCR evidence. Invalid
        candidates remain visible for diagnostics but are never fabricated.
        """
        if not self.text_scores:
            return self.best_observation.text if self.best_observation else ""
        grouped: defaultdict[str, float] = defaultdict(float)
        for text, score in self.text_scores.items():
            compact = re.sub(r"[^A-Z0-9]", "", text.upper())
            if compact:
                grouped[compact] += float(score)
        if not grouped:
            return ""
        valid = {t: w for t, w in grouped.items() if PlateRecognizer._is_vietnam_plate_pattern(t)}
        candidates = valid or grouped
        best = max(candidates, key=candidates.get)
        return PlateRecognizer._format_vietnam_plate(best)

    @property
    def stable_color(self) -> str:
        if not self.color_scores:
            return self.best_observation.plate_color if self.best_observation else "Không xác định"
        return max(self.color_scores, key=self.color_scores.get)

    @property
    def has_stable_color(self) -> bool:
        """Requires independent video observations; not a confidence percentage."""
        color = self.stable_color
        known = sum(score for key, score in self.color_scores.items() if key != "Không xác định")
        if color == "Không xác định" or known <= 0:
            return False
        return (self.color_hits.get(color, 0) >= 2 and
                self.color_scores[color] / max(sum(self.color_scores.values()), 1e-8) >= 0.62)

    @property
    def stable_category(self) -> str:
        if not self.category_scores:
            return self.best_observation.plate_category if self.best_observation else "Không xác định"
        return max(self.category_scores, key=self.category_scores.get)

    @property
    def consensus_strength(self) -> float:
        """Exact-string consensus; positional similarity is not an identity match."""
        if not self.text_scores:
            return 0.0
        weights: defaultdict[str, float] = defaultdict(float)
        for text, score in self.text_scores.items():
            compact = re.sub(r"[^A-Z0-9]", "", text.upper())
            if compact:
                weights[compact] += max(0.0, float(score))
        total = sum(weights.values())
        selected = re.sub(r"[^A-Z0-9]", "", self.stable_text.upper())
        return weights.get(selected, 0.0) / total if total > 0 else 0.0

    @property
    def supporting_reads(self) -> int:
        """Only exact agreeing observations count as independent reads."""
        selected = re.sub(r"[^A-Z0-9]", "", self.stable_text.upper())
        return sum(
            count for text, count in self.text_hits.items()
            if re.sub(r"[^A-Z0-9]", "", text.upper()) == selected
        )

    @property
    def selected_observation(self):
        key = re.sub(r"[^A-Z0-9]", "", self.stable_text.upper())
        return self.observations_by_text.get(key)

    def as_dict(self) -> dict[str, Any]:
        best = self.selected_observation or self.best_observation
        return {
            "track_id": self.track_id,
            "vehicle_type": self.vehicle_type,
            "plate_text": self.stable_text,
            "plate_color": self.stable_color,
            "plate_category": self.stable_category,
            "plate_confidence": float(best.plate_confidence if best else 0.0),
            "ocr_confidence": float(best.ocr_confidence if best else 0.0),
            "consensus_strength": float(self.consensus_strength),
        }


class PlateTracker:
    def __init__(self) -> None:
        self.records: dict[int, PlateTrackRecord] = {}
        self.settings = get_app_settings()

    def _is_stable(self, record: PlateTrackRecord) -> bool:
        if not record.stable_text:
            return False
        min_reads = int(self.settings.get("anpr_min_consensus_reads", 2))
        high_single = float(self.settings.get("anpr_high_conf_single_read", 0.82))
        min_strength = float(self.settings.get("anpr_consensus_strength", 0.64))
        best_conf = float(record.best_observation.ocr_confidence if record.best_observation else 0.0)
        pattern_ok = PlateRecognizer._is_vietnam_plate_pattern(record.stable_text)
        if (bool(self.settings.get("anpr_allow_single_high_confidence", False))
                and record.reads == 1 and best_conf >= high_single and pattern_ok):
            return True
        return (
            record.supporting_reads >= min_reads
            and record.consensus_strength >= min_strength
            and pattern_ok
        )

    def should_read(self, track_id: int, frame_index: int, interval: int, max_reads: int) -> bool:
        record = self.records.get(track_id)
        if record is None:
            return True
        # Nếu đã có biển ổn định thì giới hạn số lần OCR; nếu chưa đọc được vẫn
        # cho thêm cơ hội nhưng không OCR dồn dập liên tiếp.
        # V20: tránh OCR vô hạn cho những xe không có biển đọc được.
        # Vẫn cho thêm thời gian để biển xe đi gần camera hơn; số lần thử
        # không vượt quá 3 lần ngân sách đọc cấu hình.
        budget = max(1, int(max_reads))
        if record.attempts >= (budget if self._is_stable(record) else budget * 3):
            return False
        return frame_index - record.last_frame >= max(1, int(interval))

    def mark_attempt(self, track_id: int, vehicle_type: str, frame_index: int) -> None:
        if track_id not in self.records:
            self.records[track_id] = PlateTrackRecord(track_id, vehicle_type)
        self.records[track_id].mark_attempt(frame_index)

    def update(self, track_id: int, vehicle_type: str, observation: PlateObservation, frame_index: int) -> None:
        if track_id not in self.records:
            self.records[track_id] = PlateTrackRecord(track_id, vehicle_type)
        self.records[track_id].add(observation, frame_index)

    def get(self, track_id: int) -> PlateTrackRecord | None:
        return self.records.get(track_id)

    @staticmethod
    def _owner_score(record: PlateTrackRecord) -> float:
        best = record.selected_observation
        if best is None:
            return 0.0
        return (
            float(record.consensus_strength) * 0.42
            + float(best.ocr_confidence) * 0.34
            + float(best.plate_confidence) * 0.18
            + min(int(record.reads), 5) * 0.012
        )

    def _unique_stable_records(self) -> list[PlateTrackRecord]:
        stable = [r for r in self.records.values() if self._is_stable(r)]
        if not bool(self.settings.get("anpr_unique_plate_owner", True)):
            return stable
        # Cùng một chuỗi biển không được gán cho hai xe/track đồng thời.
        # Trường hợp box xe chồng nhau, chỉ giữ track có evidence OCR mạnh nhất.
        owner_by_plate: dict[str, PlateTrackRecord] = {}
        for record in stable:
            key = re.sub(r"[^A-Z0-9]", "", record.stable_text.upper())
            previous = owner_by_plate.get(key)
            if previous is None or self._owner_score(record) > self._owner_score(previous):
                owner_by_plate[key] = record
        return list(owner_by_plate.values())

    def _visible_records(self) -> list[PlateTrackRecord]:
        confirmed = self._unique_stable_records()
        # Color-only results are associated with a real vehicle track, but
        # never counted as successfully recognized plate TEXT.
        confirmed_ids = {r.track_id for r in confirmed}
        colors = [r for r in self.records.values()
                  if r.track_id not in confirmed_ids and not r.text_scores and r.has_stable_color]
        return confirmed + colors

    def live_records(self, limit: int = 5) -> list[dict[str, Any]]:
        records = self._visible_records()
        records.sort(key=lambda r:(bool(self._is_stable(r)), self._owner_score(r), r.reads), reverse=True)
        return [r.as_dict() for r in records[:limit]]

    def final_records(self) -> list[dict[str, Any]]:
        records = self._visible_records()
        records.sort(key=lambda r: r.track_id)
        return [r.as_dict() for r in records]


class PlateRecognizer:
    """ANPR V11: ưu tiên model biển số VN local + OCR đa biến thể + voting nhiều frame."""

    def __init__(self) -> None:
        self.settings = get_app_settings()
        self.detector: YOLO | None = None
        self.ocr_reader = None
        self.sr = None
        self.detector_error = ""
        self.ocr_error = ""
        self.sr_error = ""

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _ocr_gpu_enabled(self) -> bool:
        mode = str(self.settings.get("ocr_gpu", "auto")).lower()
        if mode in {"1", "yes", "true", "cuda", "gpu"}:
            return self._cuda_available()
        if mode in {"0", "no", "false", "cpu"}:
            return False
        return self._cuda_available()

    def _ensure_plate_model(self) -> Path | None:
        # V11 ưu tiên model fine-tune cho biển số Việt Nam nếu người dùng đặt vào models/.
        local_value = str(self.settings.get("anpr_local_model", "models/vn_license_plate.pt") or "").strip()
        if local_value:
            local_path = Path(local_value)
            if not local_path.is_absolute():
                local_path = ROOT_DIR / local_path
            if local_path.exists() and local_path.stat().st_size > 100_000:
                return local_path

        # Fallback an toàn: model biển số pretrained đã dùng từ V9/V10.
        if PLATE_MODEL_PATH.exists() and PLATE_MODEL_PATH.stat().st_size > 100_000:
            return PLATE_MODEL_PATH
        try:
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(
                repo_id=self.settings["anpr_detector_repo"],
                filename=self.settings["anpr_detector_filename"],
            )
            shutil.copy2(cached, PLATE_MODEL_PATH)
            return PLATE_MODEL_PATH
        except Exception as exc:
            self.detector_error = str(exc)
            return None

    def _load_detector(self) -> YOLO | None:
        if self.detector is not None:
            return self.detector
        path = self._ensure_plate_model()
        if path is None:
            return None
        try:
            self.detector = YOLO(str(path))
            return self.detector
        except Exception as exc:
            self.detector_error = str(exc)
            return None

    def _load_ocr(self):
        if self.ocr_reader is not None:
            return self.ocr_reader
        try:
            import easyocr
            storage = MODELS_DIR / "easyocr"
            storage.mkdir(parents=True, exist_ok=True)
            self.ocr_reader = easyocr.Reader(
                ["en"],
                gpu=self._ocr_gpu_enabled(),
                model_storage_directory=str(storage),
                download_enabled=True,
                verbose=False,
            )
            return self.ocr_reader
        except Exception as exc:
            self.ocr_error = str(exc)
            return None

    def _load_sr(self):
        if not bool(self.settings.get("anpr_super_resolution", True)):
            return None
        if self.sr is not None:
            return self.sr
        try:
            if not SR_MODEL_PATH.exists() or SR_MODEL_PATH.stat().st_size < 100_000:
                try:
                    urllib.request.urlretrieve(SR_MODEL_URL, SR_MODEL_PATH)
                except Exception as exc:
                    self.sr_error = f"Không tải được FSRCNN: {exc}"
                    return None
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(str(SR_MODEL_PATH))
            sr.setModel("fsrcnn", 3)
            self.sr = sr
            return self.sr
        except Exception as exc:
            self.sr_error = str(exc)
            return None

    @staticmethod
    def _clamp_box(box, width: int, height: int) -> tuple[int, int, int, int] | None:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, min(x1, width - 1)); x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height - 1)); y2 = max(0, min(y2, height))
        if x2 - x1 < 15 or y2 - y1 < 8:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _heuristic_plate_boxes(vehicle_crop: np.ndarray) -> list[tuple[int,int,int,int,float]]:
        h, w = vehicle_crop.shape[:2]
        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 60, 60)
        grad = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
        _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if ch <= 0:
                continue
            ratio = cw / ch
            area_ratio = (cw * ch) / max(w * h, 1)
            if 1.2 <= ratio <= 6.5 and 0.008 <= area_ratio <= 0.28 and cw >= 28 and ch >= 12:
                score = min(1.0, area_ratio * 8.0) + (0.2 if y > h * 0.35 else 0.0)
                candidates.append((x, y, x+cw, y+ch, score))
        candidates.sort(key=lambda x: x[4], reverse=True)
        return candidates[:4]

    def _plate_candidates(self, vehicle_crop: np.ndarray, high_accuracy: bool = False) -> list[tuple[int,int,int,int,float]]:
        detector = self._load_detector()
        h, w = vehicle_crop.shape[:2]
        candidates: list[tuple[int,int,int,int,float]] = []
        if detector is not None:
            try:
                device = None
                mode = str(self.settings.get("compute_device", "auto")).lower()
                if mode == "auto":
                    device = 0 if self._cuda_available() else "cpu"
                elif mode not in {"", "none"}:
                    device = 0 if mode in {"cuda", "gpu"} else mode
                size = int(self.settings.get("cuda_anpr_plate_size" if self._cuda_available() else "cpu_anpr_plate_size", self.settings["anpr_plate_size"]))
                if high_accuracy:
                    size = max(size, 640)
                def scan(crop, offset_y=0):
                    result = detector.predict(crop, conf=float(self.settings["anpr_plate_conf"]),
                        iou=0.50, imgsz=size, max_det=6, device=device,
                        half=bool(self.settings.get("half_on_cuda", True) and self._cuda_available() and device != "cpu"),
                        verbose=False)[0]
                    for box in (result.boxes if result.boxes is not None else []):
                        x1,y1,x2,y2 = box.xyxy[0].tolist()
                        clamped = self._clamp_box((x1,y1+offset_y,x2,y2+offset_y), w, h)
                        if clamped is not None:
                            # Report the detector's actual confidence, not a geometry bonus.
                            candidates.append((*clamped, float(box.conf[0].item())))
                scan(vehicle_crop)
                # Zoom on lower vehicle region when whole-vehicle detection fails.
                if high_accuracy and not candidates and h >= 60:
                    y = int(h * .38)
                    scan(vehicle_crop[y:], y)
            except Exception as exc:
                self.detector_error = str(exc)
        # A trained detector returning NO plate is stronger evidence than a
        # rectangle heuristic: do not fabricate candidates from lights/logos.
        # Retain legacy heuristic only when no plate detector could be loaded,
        # and allow user override in config for investigative workflows.
        if not candidates and (detector is None or self.settings.get("anpr_heuristic_fallback", False)):
            candidates = self._heuristic_plate_boxes(vehicle_crop)
        candidates.sort(key=lambda x: x[4], reverse=True)
        kept: list[tuple[int,int,int,int,float]] = []
        for cand in candidates:
            x1, y1, x2, y2, score = cand
            area = max((x2-x1)*(y2-y1), 1)
            duplicate = False
            for kx1, ky1, kx2, ky2, _ in kept:
                ix1, iy1 = max(x1,kx1), max(y1,ky1)
                ix2, iy2 = min(x2,kx2), min(y2,ky2)
                inter = max(0,ix2-ix1) * max(0,iy2-iy1)
                karea = max((kx2-kx1)*(ky2-ky1),1)
                if inter / max(min(area,karea),1) >= 0.78:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
            if len(kept) >= 4:
                break
        return kept

    @staticmethod
    def _classify_color(plate: np.ndarray) -> tuple[str, str]:
        """Estimate plate *background* from genuine plate pixels, abstaining if ambiguous.

        White glare over blue/yellow plates and dark glyph strokes are common.
        Use both inner and border samples, then require a dominant color. This
        is a simple CV heuristic, NOT a calibrated color probability.
        """
        if plate is None or plate.size == 0 or plate.ndim != 3 or plate.shape[2] < 3:
            return "Không xác định", "Không xác định"
        h0, w0 = plate.shape[:2]
        if h0 < 8 or w0 < 15:
            return "Không xác định", "Không xác định"
        hsv = cv2.cvtColor(plate[:, :, :3], cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        # Ignore extremely dark glyphs and blown-out glare when looking for
        # chromatic plate colors. A background must occupy a substantial area.
        useful = (v >= 55) & (v <= 252)
        # Border ring often has background pixels even when OCR glyphs cover core.
        border = np.zeros_like(useful, dtype=bool)
        dy=max(1,int(h0*.20)); dx=max(1,int(w0*.13))
        border[:dy,:]=True; border[-dy:,:]=True
        border[:,:dx]=True; border[:,-dx:]=True
        # Border contributes some votes but no votes are invented.
        def coverage(mask):
            inner = np.count_nonzero(mask & useful) / max(np.count_nonzero(useful), 1)
            outer = np.count_nonzero(mask & useful & border) / max(np.count_nonzero(useful & border), 1)
            return 0.60*inner + 0.40*outer
        shares = {
            "Vàng": coverage((h >= 14) & (h <= 42) & (s >= 65) & (v >= 85)),
            "Xanh": coverage((h >= 87) & (h <= 137) & (s >= 60) & (v >= 65)),
            "Đỏ": coverage(((h <= 11) | (h >= 170)) & (s >= 95) & (v >= 65)),
            "Trắng": coverage((s <= 60) & (v >= 155)),
        }
        ordered = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)
        best, score = ordered[0]; runner_up = ordered[1][1]
        # Do not call an overexposed or multi-colored crop confidently white.
        limit = .32 if best == "Trắng" else .27
        if score < limit or (score - runner_up) < .085:
            return "Không xác định", "Không xác định"
        categories = {
            "Vàng": "Nền vàng (không suy luận loại chủ xe)",
            "Xanh": "Nền xanh (không suy luận loại chủ xe)",
            "Đỏ": "Nền đỏ (không suy luận loại chủ xe)",
            "Trắng": "Nền trắng (không suy luận loại chủ xe)",
        }
        return best, categories[best]

    @staticmethod
    def _normalize_text(text: str) -> str:
        raw = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
        if len(raw) < 6 or len(raw) > 11:
            return raw
        digit_map = str.maketrans({"O":"0", "Q":"0", "I":"1", "L":"1", "Z":"2", "S":"5", "B":"8"})
        if len(raw) >= 2:
            raw = raw[:2].translate(digit_map) + raw[2:]
        if len(raw) >= 5:
            raw = raw[:-5] + raw[-5:].translate(digit_map)
        if len(raw) == 8 and raw[:2].isdigit() and raw[2].isalpha() and raw[3:].isdigit():
            return f"{raw[:3]}-{raw[3:6]}.{raw[6:]}"
        if len(raw) == 9 and raw[:2].isdigit() and raw[2].isalpha() and raw[3].isalnum() and raw[4:].isdigit():
            return f"{raw[:4]}-{raw[4:7]}.{raw[7:]}"
        return raw

    @staticmethod
    def _repair_vietnam_plate(text: str) -> tuple[str, float]:
        """Sửa có kiểm soát các nhầm OCR theo vị trí biển Việt Nam.

        Trả về (chuỗi, penalty). penalty=1 nghĩa là không sửa được hợp lệ.
        """
        raw = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
        if PlateRecognizer._is_vietnam_plate_pattern(raw):
            return PlateRecognizer._format_vietnam_plate(raw), 0.0
        if len(raw) not in (8, 9):
            return text, 1.0
        to_digit = {
            "O":"0", "Q":"0", "D":"0", "I":"1", "L":"1",
            "Z":"2", "S":"5", "B":"8", "G":"6", "T":"7",
        }
        to_letter = {
            "0":"D", "1":"I", "2":"Z", "4":"A", "5":"S",
            "6":"G", "7":"T", "8":"B",
        }
        chars = list(raw)
        corrections = 0
        for i in (0, 1):
            if not chars[i].isdigit() and chars[i] in to_digit:
                chars[i] = to_digit[chars[i]]
                corrections += 1
        if not chars[2].isalpha() and chars[2] in to_letter:
            chars[2] = to_letter[chars[2]]
            corrections += 1
        for i in range(len(chars) - 5, len(chars)):
            if not chars[i].isdigit() and chars[i] in to_digit:
                chars[i] = to_digit[chars[i]]
                corrections += 1
        candidate = "".join(chars)
        if PlateRecognizer._is_vietnam_plate_pattern(candidate):
            return PlateRecognizer._format_vietnam_plate(candidate), min(0.35, corrections * 0.08)
        return text, 1.0

    @staticmethod
    def _format_vietnam_plate(text: str) -> str:
        """Chuẩn hóa cách hiển thị sau OCR, chỉ khi cấu trúc đã hợp lệ."""
        compact = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
        if re.fullmatch(r"\d{2}[A-Z]\d{5}", compact):
            return f"{compact[:3]}-{compact[3:6]}.{compact[6:]}"
        if re.fullmatch(r"\d{2}[A-Z][A-Z0-9]\d{5}", compact):
            return f"{compact[:4]}-{compact[4:7]}.{compact[7:]}"
        if re.fullmatch(r"\d{2}(?:NG|NN|QT)\d{4,6}", compact):
            return compact
        return text

    @staticmethod
    def _category_from_text(text: str, color: str, category: str) -> str:
        compact = re.sub(r"[^A-Z0-9]", "", text.upper())
        if "NG" in compact or "NN" in compact or compact.startswith("QT"):
            return "Nhóm ngoại giao/nước ngoài (theo ký hiệu OCR)"
        return category

    @staticmethod
    def _pattern_matches_vehicle(text: str, vehicle_type: str) -> bool:
        """Ràng buộc cấu trúc biển theo loại xe để tránh OCR đúng pattern nhưng sai xe.

        Ví dụ ảnh ô tô mà OCR ra 12G4-280.43 có cấu trúc thường gặp ở biển
        xe máy (2 số + 2 ký tự + 5 số), nên V13 không công bố nó cho Ô tô.
        """
        compact = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
        v = (vehicle_type or "").strip().lower()
        if re.fullmatch(r"\d{2}(?:NG|NN|QT)\d{4,6}", compact):
            return True
        if v in {"ô tô", "xe buýt", "xe tải", "car", "bus", "truck"}:
            # Không coi 9 ký tự là biển xe máy: các dạng biển 4 ký tự đầu
            # cũng có thể xuất hiện ở ô tô. Loại xe không đủ để suy ra
            # cấu trúc biển; xác minh bằng OCR/chuỗi đọc ổn định.
            return bool(re.fullmatch(r"\d{2}[A-Z][A-Z0-9]?\d{5}", compact))
        if v in {"xe máy", "motorcycle"}:
            return bool(
                re.fullmatch(r"\d{2}[A-Z][A-Z0-9]\d{5}", compact)
                or re.fullmatch(r"\d{2}[A-Z]\d{5}", compact)
            )
        return PlateRecognizer._is_vietnam_plate_pattern(compact)

    @staticmethod
    def _candidate_geometry_score(
        box: tuple[int, int, int, int], crop_shape: tuple[int, int], vehicle_type: str = ""
    ) -> float:
        """Chấm điểm vị trí biển bên trong box xe, giảm đọc nhầm biển của xe kế bên."""
        x1, y1, x2, y2 = box
        h, w = crop_shape
        if w <= 0 or h <= 0:
            return 0.0
        bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
        cx = (x1 + x2) / 2.0 / w
        cy = (y1 + y2) / 2.0 / h
        aspect = bw / max(bh, 1)
        area_ratio = (bw * bh) / max(w * h, 1)

        score = 0.0
        # Biển thường nằm trong thân xe, ưu tiên nửa dưới; xe máy cho vùng rộng hơn.
        if 0.08 <= cx <= 0.92:
            score += 0.20
        if (0.30 <= cy <= 0.96) if (vehicle_type or "").lower() in {"xe máy", "motorcycle"} else (0.42 <= cy <= 0.94):
            score += 0.30
        if 1.25 <= aspect <= 6.8:
            score += 0.22
        if 0.0025 <= area_ratio <= 0.18:
            score += 0.18
        # Candidate chạm sát biên crop dễ là biển của xe khác nằm ngoài box chính.
        margin_x = min(x1, w - x2) / max(w, 1)
        if margin_x >= 0.01:
            score += 0.10
        return float(np.clip(score, 0.0, 1.0))

    @staticmethod
    def _rectify_perspective(plate: np.ndarray) -> np.ndarray:
        """Thử hiệu chỉnh phối cảnh nhẹ trước OCR; fallback nguyên ảnh nếu không chắc."""
        if plate is None or plate.size == 0:
            return plate
        h, w = plate.shape[:2]
        if w < 40 or h < 14:
            return plate
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 45, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]
        best = None
        best_area = 0.0
        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.025 * peri, True)
            area = cv2.contourArea(approx)
            if len(approx) == 4 and area > best_area and area >= 0.28 * w * h:
                best = approx.reshape(4, 2).astype(np.float32)
                best_area = area
        if best is None:
            return plate
        pts = best
        s = pts.sum(axis=1); d = np.diff(pts, axis=1).reshape(-1)
        rect = np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)
        tl, tr, br, bl = rect
        max_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if max_w < 30 or max_h < 10 or max_w / max(max_h, 1) < 1.1:
            return plate
        dst = np.array([[0,0],[max_w-1,0],[max_w-1,max_h-1],[0,max_h-1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(plate, matrix, (max_w, max_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _deskew(plate: np.ndarray) -> np.ndarray:
        if plate.size == 0:
            return plate
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 50, 160)
        points = np.column_stack(np.where(edges > 0))
        if len(points) < 30:
            return plate
        rect = cv2.minAreaRect(points[:, ::-1].astype(np.float32))
        angle = float(rect[-1])
        if angle < -45:
            angle += 90
        if angle > 45:
            angle -= 90
        if abs(angle) < 0.8 or abs(angle) > 18:
            return plate
        h, w = plate.shape[:2]
        matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        return cv2.warpAffine(plate, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def _super_resolve(self, plate: np.ndarray, high_accuracy: bool = False) -> np.ndarray:
        if plate.size == 0:
            return plate
        # V11.1: FSRCNN chỉ bật trên CUDA hoặc khi người dùng ép bật cho CPU.
        # Trên CPU, DNN super-resolution có thể làm video chậm rõ rệt; bicubic/Lanczos
        # cho OCR thực tế nhanh hơn nhiều và vẫn đủ tốt khi kết hợp voting nhiều frame.
        allow_sr_model = bool(self.settings.get("anpr_sr_on_cpu", False)) or self._cuda_available()
        sr = self._load_sr() if allow_sr_model else None
        if sr is not None and max(plate.shape[:2]) <= 500:
            try:
                return sr.upsample(plate)
            except Exception as exc:
                self.sr_error = str(exc)
        scale = int(self.settings.get("anpr_sr_scale", 3)) if plate.shape[1] < 180 else 2
        return cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _is_vietnam_plate_pattern(text: str) -> bool:
        compact = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
        patterns = (
            r"^\d{2}[A-Z]\d{5}$",                 # 65A12345
            r"^\d{2}[A-Z][A-Z0-9]\d{5}$",        # 51D112345 / 59T112345
            r"^\d{2}(?:NG|NN|QT)\d{4,6}$",       # ngoại giao / nước ngoài
            r"^[A-Z]{2}\d{5}$",                    # một số nhóm biển đặc thù
        )
        return any(re.fullmatch(pattern, compact) for pattern in patterns)

    @staticmethod
    def _plate_quality_score(plate: np.ndarray) -> float:
        if plate is None or plate.size == 0:
            return 0.0
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        # Laplacian variance: chỉ dùng như bộ lọc ảnh quá mờ, không coi là confidence AI.
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _plausibility_score(text: str) -> float:
        compact = re.sub(r"[^A-Z0-9]", "", text.upper())
        score = 0.0
        if 7 <= len(compact) <= 9:
            score += 0.15
        if len(compact) >= 3 and compact[:2].isdigit():
            prefix = int(compact[:2])
            if 10 <= prefix <= 99:
                score += 0.12
        if len(compact) >= 3 and compact[2].isalpha():
            score += 0.10
        if len(compact) >= 5 and sum(ch.isdigit() for ch in compact[-5:]) >= 4:
            score += 0.10
        if PlateRecognizer._is_vietnam_plate_pattern(compact):
            score += 0.28
        else:
            score -= 0.05
        return score

    def _ocr(self, plate: np.ndarray, high_accuracy: bool = False) -> tuple[str, float]:
        reader = self._load_ocr()
        if reader is None or plate.size == 0:
            return "", 0.0

        rectified = self._rectify_perspective(plate)
        deskewed = self._deskew(rectified)
        enlarged = self._super_resolve(deskewed, high_accuracy=high_accuracy)
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 5, 35, 35)
        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
        sharpen = cv2.addWeighted(enhanced, 1.65, blur, -0.65, 0)
        adaptive = cv2.adaptiveThreshold(sharpen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)
        _, otsu = cv2.threshold(sharpen, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        all_variants = (enlarged, enhanced, sharpen, adaptive, cv2.bitwise_not(adaptive), otsu)
        if high_accuracy:
            # V47: selectively add contrast/gamma variations for low-contrast crops.
            # These variants are correlated, never treated as independent OCR reads.
            contrast = float(np.std(gray))
            extra = ()
            if bool(self.settings.get("anpr_quality_adaptive_ocr", True)) and contrast < 52.0:
                gamma_lut = np.array([min(255, round((i/255.0)**0.78*255))
                                      for i in range(256)], dtype=np.uint8)
                extra = (cv2.LUT(gray, gamma_lut),
                         cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4)).apply(gray))
            # Ảnh tĩnh: ưu tiên chính xác, thử thêm biến thể khi tương phản yếu.
            variants = (cv2.resize(plate, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),) + all_variants + extra
        elif bool(self.settings.get("anpr_fast_ocr", True)):
            # Video/camera: ưu tiên realtime, dùng ít biến thể rồi bù bằng voting nhiều frame.
            variants = all_variants[:4] if self._cuda_available() else (enhanced, sharpen)
        else:
            variants = all_variants

        allow = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        candidates: list[tuple[str, float]] = []
        for img in variants:
            try:
                results = reader.readtext(img, detail=1, paragraph=False, allowlist=allow)
            except Exception:
                continue
            tokens: list[tuple[float, float, str, float]] = []
            for box, txt, conf in results:
                norm = self._normalize_text(txt)
                repaired, penalty = self._repair_vietnam_plate(norm)
                if penalty < 1.0:
                    norm = repaired
                adj_conf = max(0.0, float(conf) - (penalty if penalty < 1.0 else 0.0))
                if len(re.sub(r"[^A-Z0-9]", "", norm)) >= 2:
                    ys = [float(p[1]) for p in box]
                    xs = [float(p[0]) for p in box]
                    tokens.append((sum(ys)/len(ys), sum(xs)/len(xs), norm, adj_conf))
                    if len(re.sub(r"[^A-Z0-9]", "", norm)) >= 6:
                        candidates.append((norm, adj_conf))
            if tokens:
                # EasyOCR có thể tách biển 2 dòng. Ghép theo thứ tự trên->dưới, trái->phải.
                tokens.sort(key=lambda x: (round(x[0] / max(img.shape[0] * 0.22, 1)), x[1]))
                joined_raw = "".join(re.sub(r"[^A-Z0-9]", "", t[2]) for t in tokens)
                joined = self._normalize_text(joined_raw)
                repaired, penalty = self._repair_vietnam_plate(joined)
                if penalty < 1.0:
                    joined = repaired
                if len(re.sub(r"[^A-Z0-9]", "", joined)) >= 6:
                    conf = max(0.0, sum(t[3] for t in tokens) / len(tokens) - (penalty if penalty < 1.0 else 0.0))
                    candidates.append((joined, conf))
            # CPU nhanh: dừng các lần OCR tiếp theo khi đã đọc được một
            # biển đúng mẫu Việt Nam và có độ tin cậy cao. Nếu chưa đạt,
            # vẫn chạy tiếp các biến thể để tránh bỏ sót.
            if (
                not high_accuracy
                and not self._cuda_available()
                and bool(self.settings.get("anpr_early_accept_cpu", True))
                and any(conf >= 0.78 and self._is_vietnam_plate_pattern(text)
                        for text, conf in candidates)
            ):
                break

        if not candidates:
            return "", 0.0
        # Gộp candidate trùng từ nhiều biến thể ảnh, nhờ vậy OCR ổn định hơn.
        score_by_text: defaultdict[str, float] = defaultdict(float)
        best_conf: defaultdict[str, float] = defaultdict(float)
        for text, conf in candidates:
            repaired, penalty = self._repair_vietnam_plate(text)
            if penalty < 1.0:
                text = repaired
                conf = max(0.0, conf - penalty * 0.5)
            score_by_text[text] += conf + self._plausibility_score(text)
            best_conf[text] = max(best_conf[text], conf)
        best_text = max(score_by_text, key=score_by_text.get)
        # Different preprocessing variants are correlated views of ONE image,
        # not independent observations. Never inflate OCR confidence using them.
        final_conf = min(1.0, best_conf[best_text])
        repaired, penalty = self._repair_vietnam_plate(best_text)
        if penalty < 1.0:
            best_text = repaired
            final_conf = max(0.0, final_conf - penalty * 0.35)
        else:
            best_text = self._format_vietnam_plate(best_text)
        return best_text, final_conf

    def recognize_vehicle_crop(
        self, vehicle_crop: np.ndarray, vehicle_type: str = "", high_accuracy: bool = False,
        candidates_override: list[tuple[int,int,int,int,float]] | None = None,
        allow_color_only: bool = True,
    ) -> PlateObservation | None:
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None
        h, w = vehicle_crop.shape[:2]
        if w < int(self.settings["anpr_min_vehicle_width"]) or h < 35:
            return None

        candidates = (candidates_override if candidates_override is not None else
                      self._plate_candidates(vehicle_crop, high_accuracy=high_accuracy))
        best_color_only: PlateObservation | None = None
        best: PlateObservation | None = None
        best_score = -1.0
        # CPU: tối đa 2 vùng biển số tiềm năng/xe; nếu cần quét kỹ,
        # tăng anpr_max_candidates_cpu trong config.ini lên 4.
        if not high_accuracy and not self._cuda_available():
            candidates = candidates[:int(self.settings.get("anpr_max_candidates_cpu", 2))]
        for x1, y1, x2, y2, plate_conf in candidates:
            geometry = self._candidate_geometry_score((x1, y1, x2, y2), (h, w), vehicle_type)
            if geometry < float(self.settings.get("anpr_geometry_min_score", 0.18)):
                continue
            # Padding vừa đủ; crop quá rộng dễ lẫn logo/đèn, crop quá sát mất ký tự biên.
            pw = x2 - x1; ph = y2 - y1
            px = max(2, int(pw * 0.055)); py = max(2, int(ph * 0.12))
            ax1 = max(0, x1-px); ay1 = max(0, y1-py)
            ax2 = min(vehicle_crop.shape[1], x2+px); ay2 = min(vehicle_crop.shape[0], y2+py)
            plate = vehicle_crop[ay1:ay2, ax1:ax2]
            if plate.size == 0:
                continue
            quality = self._plate_quality_score(plate)
            min_quality = float(self.settings.get("anpr_quality_min", 28.0))
            # On a deliberate still-image quality pass, do not reject a small
            # low-contrast plate solely on Laplacian variance. OCR may recover
            # visible characters after controlled contrast enhancement. Truly
            # blank/tiny crops still abstain; this does NOT invent missing text.
            if quality < min_quality and plate.shape[1] < 150:
                if not (high_accuracy and quality >= 4.0 and plate.shape[1] >= 24 and plate.shape[0] >= 12):
                    continue
            color, category = self._classify_color(vehicle_crop[y1:y2, x1:x2])
            if allow_color_only and color != "Không xác định":
                if best_color_only is None or plate_conf > best_color_only.plate_confidence:
                    best_color_only = PlateObservation(
                        text="", plate_color=color, plate_category=category,
                        plate_confidence=float(plate_conf), ocr_confidence=0.0,
                        plate_box=(x1, y1, x2, y2),
                    )
            text, ocr_conf = self._ocr(plate, high_accuracy=high_accuracy)
            min_ocr = float(self.settings.get("anpr_static_min_ocr_conf", self.settings["anpr_ocr_conf"])) if high_accuracy else float(self.settings["anpr_ocr_conf"])
            if not text or ocr_conf < min_ocr:
                continue
            if bool(self.settings.get("anpr_require_vietnam_pattern", False)) and not self._is_vietnam_plate_pattern(text):
                continue
            # Ràng buộc theo loại xe: loại bỏ tình huống ô tô bị gán biển dạng xe máy.
            if not self._pattern_matches_vehicle(text, vehicle_type):
                continue
            category = self._category_from_text(text, color, category)
            quality_bonus = min(0.08, max(0.0, (quality - min_quality) / 600.0))
            score = (
                float(plate_conf) * 0.26
                + float(ocr_conf) * 0.50
                + self._plausibility_score(text) * 0.12
                + float(geometry) * 0.24
                + quality_bonus
            )
            if score > best_score:
                best_score = score
                best = PlateObservation(
                    text=text,
                    plate_color=color,
                    plate_category=category,
                    plate_confidence=float(plate_conf),
                    ocr_confidence=float(ocr_conf),
                    plate_box=(x1, y1, x2, y2),
                )
        return best if best is not None else best_color_only

    def recognize_frame_multi(
        self, frame: np.ndarray, vehicles: list[tuple[tuple[float,float,float,float], str]],
        high_accuracy: bool = True,
    ) -> dict[int, PlateObservation]:
        """Detect multiple plates once on original frame; match to different vehicles.

        Returned keys are indexes into ``vehicles``. No global crop or OCR
        results are claimed if the dedicated detector is unavailable.
        """
        if frame is None or frame.size == 0 or not vehicles:
            return {}
        detector = self._load_detector()
        if detector is None:
            return {}
        h, w = frame.shape[:2]
        try:
            mode = str(self.settings.get("compute_device", "auto")).lower()
            device = (0 if self._cuda_available() else "cpu") if mode == "auto" else (
                0 if mode in {"gpu", "cuda"} else mode)
            imgsz = int(self.settings.get("anpr_global_plate_size", 1280))
            max_plates = int(self.settings.get("anpr_global_max_plates", 40))

            def scan(crop: np.ndarray, ox: int = 0, oy: int = 0):
                """Map genuine detector boxes back to the original full frame."""
                result = detector.predict(
                    crop, conf=float(self.settings["anpr_plate_conf"]), iou=0.50,
                    imgsz=imgsz, max_det=max_plates, device=device, verbose=False,
                )[0]
                found = []
                for box in result.boxes if result.boxes is not None else []:
                    local = self._clamp_box(box.xyxy[0].tolist(), crop.shape[1], crop.shape[0])
                    if local is not None:
                        x1,y1,x2,y2 = local
                        found.append((x1+ox, y1+oy, x2+ox, y2+oy, float(box.conf[0].item())))
                return found

            detected = scan(frame)
            # High-resolution still images only: a second, bounded pass over
            # overlapping tiles preserves plate pixels lost when the entire
            # 4K/large image is resized for the global YOLO pass.
            # This is an OPTIONAL recall trade-off: it increases processing time,
            # does not invent plate text, and is skipped once every target has a
            # detected candidate. Video/camera retain their realtime limits.
            enable_tiles = (high_accuracy and
                bool(self.settings.get("anpr_multi_tile_enabled", True)) and
                max(w, h) >= int(self.settings.get("anpr_multi_tile_min_side", 1400)) and
                len(detected) < len(vehicles))
            if enable_tiles:
                tile_w = min(w, max(640, int(round(w * 0.64))))
                tile_h = min(h, max(480, int(round(h * 0.64))))
                locations = [(0,0), (w-tile_w,0), (0,h-tile_h), (w-tile_w,h-tile_h)]
                seen_locations: set[tuple[int,int]] = set()
                for ox, oy in locations:
                    if (ox,oy) in seen_locations:
                        continue
                    seen_locations.add((ox,oy))
                    # Avoid expensive inference on tiles with no potential vehicle.
                    covers_vehicle = any(
                        (vx1 < ox+tile_w and vx2 > ox and vy1 < oy+tile_h and vy2 > oy)
                        for ((vx1,vy1,vx2,vy2), _) in vehicles
                    )
                    if not covers_vehicle:
                        continue
                    for candidate in scan(frame[oy:oy+tile_h, ox:ox+tile_w], ox, oy):
                        x1,y1,x2,y2,score = candidate
                        if any(
                            (max(0,min(x2,px2)-max(x1,px1)) *
                             max(0,min(y2,py2)-max(y1,py1))) /
                            max(min((x2-x1)*(y2-y1), (px2-px1)*(py2-py1)),1) >= .78
                            for px1,py1,px2,py2,_ in detected
                        ):
                            continue
                        detected.append(candidate)
            # Demo-quality still-image retry: global YOLO may detect multiple
            # boxes all around the *same* vehicle and miss another plate. A raw
            # box count is not proof that each vehicle has an assigned plate.
            # Retry only unmatched vehicle crops, within a strict time budget.
            # Video inference never calls this path (only static detect_image).
            vehicle_boxes = [item[0] for item in vehicles]
            matches = match_plates_to_vehicles(vehicle_boxes, detected)
            if (high_accuracy and bool(self.settings.get("anpr_multi_tile_enabled", True))
                    and bool(self.settings.get("anpr_targeted_retry_enabled", True))
                    and len(matches) < len(vehicles)):
                max_retry = max(0, min(int(self.settings.get("anpr_targeted_retry_max", 5)), 8))
                attempted = 0
                for index, (vehicle_box, _vtype) in enumerate(vehicles):
                    if index in matches or attempted >= max_retry:
                        continue
                    vx1, vy1, vx2, vy2 = map(float, vehicle_box)
                    vw, vh = vx2-vx1, vy2-vy1
                    if vw < 70 or vh < 45:
                        continue
                    # Pad and clamp ROI so detection has context, while keeping
                    # each genuine candidate in original-frame coordinates.
                    pad_x, pad_y = 0.07 * vw, 0.07 * vh
                    x1 = max(0, int(vx1-pad_x)); y1 = max(0, int(vy1-pad_y))
                    x2 = min(w, int(vx2+pad_x)); y2 = min(h, int(vy2+pad_y))
                    if x2-x1 < 70 or y2-y1 < 45:
                        continue
                    attempted += 1
                    for candidate in scan(frame[y1:y2, x1:x2], x1, y1):
                        cx1, cy1, cx2, cy2, _ = candidate
                        area = max((cx2-cx1)*(cy2-cy1), 1)
                        if any(
                            (max(0, min(cx2,px2)-max(cx1,px1)) *
                             max(0, min(cy2,py2)-max(cy1,py1))) /
                            max(min(area, (px2-px1)*(py2-py1)), 1) >= .78
                            for px1,py1,px2,py2,_ in detected
                        ):
                            continue
                        detected.append(candidate)
                    # Recompute match after each attempt; avoid needless scans
                    # and do not manufacture OCR for unassigned candidates.
                    matches = match_plates_to_vehicles(vehicle_boxes, detected)
                    if len(matches) == len(vehicles):
                        break
            recognized = {}
            for index, global_box in matches.items():
                (vx1,vy1,vx2,vy2), vehicle_type = vehicles[index]
                vx1,vy1,vx2,vy2 = map(int, (max(vx1,0),max(vy1,0),min(vx2,w),min(vy2,h)))
                if vx2 <= vx1 or vy2 <= vy1:
                    continue
                x1,y1,x2,y2,score = global_box
                local = (int(x1-vx1),int(y1-vy1),int(x2-vx1),int(y2-vy1),score)
                crop = frame[vy1:vy2, vx1:vx2]
                observation = self.recognize_vehicle_crop(
                    crop,vehicle_type,high_accuracy=high_accuracy,
                    candidates_override=[local],allow_color_only=True,
                )
                if observation is not None:
                    recognized[index] = observation
            return recognized
        except Exception as exc:
            self.detector_error = f"Full-frame multi-plate scan: {exc}"
            return {}


@dataclass
class AsyncPlateResult:
    track_id: int
    vehicle_type: str
    frame_index: int
    offset: tuple[int, int]
    observation: PlateObservation | None


class AsyncPlateWorker:
    """Chạy ANPR ở thread riêng để luồng đọc/video YOLO không phải chờ OCR.

    V11.1 giới hạn hàng đợi để OCR không tích backlog và tranh CPU/GPU với YOLO.
    """

    def __init__(self, recognizer: PlateRecognizer, max_workers: int = 1, max_pending: int = 2) -> None:
        self.recognizer = recognizer
        self.executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="ANPR")
        self.pending: dict[int, tuple[Future, str, int, tuple[int, int]]] = {}
        self.max_pending = max(1, int(max_pending))

    def is_pending(self, track_id: int) -> bool:
        item = self.pending.get(int(track_id))
        return bool(item and not item[0].done())

    def submit(self, track_id: int, vehicle_type: str, crop: np.ndarray, frame_index: int, offset: tuple[int, int]) -> bool:
        track_id = int(track_id)
        # Do not overwrite completed but not-yet-collected results for this ID.
        if track_id in self.pending:
            return False
        active = sum(1 for item in self.pending.values() if not item[0].done())
        if active >= self.max_pending:
            return False
        future = self.executor.submit(self.recognizer.recognize_vehicle_crop, crop.copy(), vehicle_type)
        self.pending[track_id] = (future, vehicle_type, int(frame_index), offset)
        return True

    def collect(self) -> list[AsyncPlateResult]:
        done: list[AsyncPlateResult] = []
        for track_id, item in list(self.pending.items()):
            future, vehicle_type, frame_index, offset = item
            if not future.done():
                continue
            try:
                observation = future.result()
            except Exception:
                observation = None
            done.append(AsyncPlateResult(track_id, vehicle_type, frame_index, offset, observation))
            self.pending.pop(track_id, None)
        return done

    def close(self, wait: bool = False) -> None:
        self.executor.shutdown(wait=wait, cancel_futures=not wait)
