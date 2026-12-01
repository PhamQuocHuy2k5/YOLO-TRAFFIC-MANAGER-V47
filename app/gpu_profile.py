"""Conservative VRAM-aware defaults for NVIDIA GPUs (no training needed)."""
from __future__ import annotations


def gpu_vram_gb() -> float | None:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return None


def choose_default_model(cuda_model: str, cpu_model: str, vram_gb: float | None) -> str:
    """Do not force YOLO11m onto 4/6 GB cards; respect CPU selection."""
    if vram_gb is None:
        return cpu_model
    if vram_gb < 5.0:
        return "yolo11n.pt"
    if vram_gb < 10.0:
        return "yolo11s.pt"
    return cuda_model


def safe_inference_size(configured: int, vram_gb: float | None) -> int:
    """Clamp GPU infer resolution to prevent avoidable OOM (not a benchmark)."""
    if vram_gb is None:
        return int(configured)
    ceiling = 640 if vram_gb < 5.0 else 768 if vram_gb < 8.0 else 960 if vram_gb < 12.0 else 1280
    return min(int(configured), ceiling)
