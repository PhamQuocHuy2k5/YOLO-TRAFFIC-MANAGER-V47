"""Conservative, optional image-only second-pass for poor visibility.

This module changes image pixels for a *new inference*, not the displayed source,
and never turns a quality heuristic into a detector confidence or accuracy score.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageQuality:
    mean_luminance: float
    dynamic_range: float
    detail_variance: float
    reason: str

    @property
    def retry_recommended(self) -> bool:
        return bool(self.reason)


def assess_image(frame: np.ndarray) -> ImageQuality:
    if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
        return ImageQuality(0.0, 0.0, 0.0, "")
    h, w = frame.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    sampled = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    gray = cv2.cvtColor(sampled, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    p10, p90 = np.percentile(gray, (10, 90))
    spread = float(p90 - p10)
    detail = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Do not retry a blank image: contrast enhancement cannot invent information.
    reason = ""
    if detail >= 9.0 and spread >= 13.0:
        if mean < 82.0 and p90 < 150.0:
            reason = "anh_thieu_sang"
        elif spread < 55.0 and mean < 170.0:
            reason = "tuong_phan_thap"
    return ImageQuality(mean, spread, detail, reason)


def improve_visibility(frame: np.ndarray, quality: ImageQuality) -> np.ndarray:
    """CLAHE over luminance only; mild gamma for dark frames, no RGB color distortion."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    luminance, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    luminance = clahe.apply(luminance)
    if quality.reason == "anh_thieu_sang":
        # Gamma < 1 lightens mid-tones; it does not reconstruct unreadable plates.
        lut = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** 0.85 * 255, 0, 255).astype(np.uint8)
        luminance = cv2.LUT(luminance, lut)
    return cv2.cvtColor(cv2.merge((luminance, a, b)), cv2.COLOR_LAB2BGR)
