from __future__ import annotations

from configparser import ConfigParser
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.ini"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

APP_NAME = "YOLO Traffic Manager"
APP_VERSION = "33.0 DEMO - Video + PhanLoai + BienSo"

TRAFFIC_CLASSES = {
    "person": "Người",
    "bicycle": "Xe đạp",
    "car": "Ô tô",
    "motorcycle": "Xe máy",
    "bus": "Xe buýt",
    "truck": "Xe tải",
}


def load_config() -> ConfigParser:
    parser = ConfigParser()
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {CONFIG_PATH}")
    parser.read(CONFIG_PATH, encoding="utf-8")
    return parser


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def _stride32(value: int, low: int = 320, high: int = 1920) -> int:
    value = max(low, min(int(value), high))
    return int(round(value / 32) * 32)


def get_app_settings() -> dict:
    cfg = load_config()
    model_value = cfg.get("app", "model", fallback="yolo11s.pt").strip()
    cpu_default_model = cfg.get("app", "cpu_default_model", fallback="yolo11s.pt").strip()
    cuda_default_model = cfg.get("app", "cuda_default_model", fallback="yolo11m.pt").strip()
    confidence = cfg.getfloat("app", "confidence", fallback=0.38)
    image_size = _stride32(cfg.getint("app", "image_size", fallback=1280))
    video_size = _stride32(cfg.getint("app", "video_size", fallback=1280))
    iou = _clamp(cfg.getfloat("app", "iou", fallback=0.55), 0.10, 0.95)
    max_det = max(50, min(cfg.getint("app", "max_det", fallback=900), 3000))
    tracker = cfg.get("app", "tracker", fallback="trackers/traffic_botsort.yaml").strip()
    tracker_path = Path(tracker)
    if tracker and not tracker_path.is_absolute():
        candidate = ROOT_DIR / tracker_path
        if candidate.exists():
            tracker = str(candidate)

    class_conf = {
        "person": _clamp(cfg.getfloat("app", "class_conf_person", fallback=0.24), 0.05, 0.95),
        "bicycle": _clamp(cfg.getfloat("app", "class_conf_bicycle", fallback=0.18), 0.05, 0.95),
        "car": _clamp(cfg.getfloat("app", "class_conf_car", fallback=0.18), 0.05, 0.95),
        "motorcycle": _clamp(cfg.getfloat("app", "class_conf_motorcycle", fallback=0.18), 0.05, 0.95),
        "bus": _clamp(cfg.getfloat("app", "class_conf_bus", fallback=0.24), 0.05, 0.95),
        "truck": _clamp(cfg.getfloat("app", "class_conf_truck", fallback=0.24), 0.05, 0.95),
    }

    left = _clamp(cfg.getfloat("app", "roi_left", fallback=0.01), 0.0, 0.45)
    top = _clamp(cfg.getfloat("app", "roi_top", fallback=0.01), 0.0, 0.45)
    right = _clamp(cfg.getfloat("app", "roi_right", fallback=0.99), 0.55, 1.0)
    bottom = _clamp(cfg.getfloat("app", "roi_bottom", fallback=0.99), 0.55, 1.0)
    if right <= left:
        left, right = 0.0, 1.0
    if bottom <= top:
        top, bottom = 0.0, 1.0

    return {
        "model": model_value or "yolo11s.pt",
        "cpu_default_model": cpu_default_model or "yolo11s.pt",
        "cuda_default_model": cuda_default_model or "yolo11m.pt",
        "confidence": _clamp(confidence, 0.05, 0.95),
        "image_size": image_size,
        "cpu_image_size": _stride32(cfg.getint("app", "cpu_image_size", fallback=960)),
        "cuda_image_size": _stride32(cfg.getint("app", "cuda_image_size", fallback=1280)),
        "cpu_tta_image": cfg.getboolean("app", "cpu_tta_image", fallback=False),
        "cuda_tta_image": cfg.getboolean("app", "cuda_tta_image", fallback=True),
        "cpu_tile_trigger": max(960, cfg.getint("app", "cpu_tile_trigger", fallback=2200)),
        "cuda_tile_trigger": max(960, cfg.getint("app", "cuda_tile_trigger", fallback=1700)),
        "image_anpr_max_vehicles_cpu": max(1, min(cfg.getint("app", "image_anpr_max_vehicles_cpu", fallback=5), 20)),
        "image_anpr_max_vehicles_cuda": max(1, min(cfg.getint("app", "image_anpr_max_vehicles_cuda", fallback=12), 30)),
        "image_anpr_high_accuracy_cpu": cfg.getboolean("app", "image_anpr_high_accuracy_cpu", fallback=False),
        "image_anpr_high_accuracy_cuda": cfg.getboolean("app", "image_anpr_high_accuracy_cuda", fallback=True),
        "video_size": video_size,
        "iou": iou,
        "max_det": max_det,
        "tracker": tracker or "trackers/traffic_botsort.yaml",
        "tta_image": cfg.getboolean("app", "tta_image", fallback=True),
        "agnostic_nms": cfg.getboolean("app", "agnostic_nms", fallback=True),
        "image_tiling": cfg.getboolean("app", "image_tiling", fallback=True),
        "tile_size": _stride32(cfg.getint("app", "tile_size", fallback=960)),
        "tile_trigger": max(640, cfg.getint("app", "tile_trigger", fallback=1400)),
        "tile_overlap": _clamp(cfg.getfloat("app", "tile_overlap", fallback=0.20), 0.05, 0.45),
        "tile_edge_penalty": _clamp(cfg.getfloat("app", "tile_edge_penalty", fallback=0.94), 0.50, 1.00),
        "fusion_iou": _clamp(cfg.getfloat("app", "fusion_iou", fallback=0.52), 0.20, 0.90),
        "conflict_iou": _clamp(cfg.getfloat("app", "conflict_iou", fallback=0.78), 0.50, 0.98),
        "min_track_hits": max(1, min(cfg.getint("app", "min_track_hits", fallback=3), 30)),
        "track_detector_conf": _clamp(cfg.getfloat("app", "track_detector_conf", fallback=0.14), 0.05, 0.50),
        "report_min_conf": _clamp(cfg.getfloat("app", "report_min_conf", fallback=0.30), 0.05, 0.80),
        "class_conf": class_conf,
        "vehicle_only": cfg.getboolean("app", "vehicle_only", fallback=True),
        "merge_tracklets": cfg.getboolean("app", "merge_tracklets", fallback=True),
        "track_merge_gap": max(1, min(cfg.getint("app", "track_merge_gap", fallback=45), 300)),
        "track_merge_distance": _clamp(cfg.getfloat("app", "track_merge_distance", fallback=0.035), 0.005, 0.20),
        "roi_enabled": cfg.getboolean("app", "roi_enabled", fallback=True),
        "roi_bounds": (left, top, right, bottom),
        "counting_line_enabled": cfg.getboolean("app", "counting_line_enabled", fallback=True),
        "counting_line_y": _clamp(cfg.getfloat("app", "counting_line_y", fallback=0.55), 0.10, 0.90),
        "counting_line_x1": _clamp(cfg.getfloat("app", "counting_line_x1", fallback=.05), .0,1.),
        "counting_line_y1": _clamp(cfg.getfloat("app", "counting_line_y1", fallback=cfg.getfloat("app","counting_line_y",fallback=.55)), .0,1.),
        "counting_line_x2": _clamp(cfg.getfloat("app", "counting_line_x2", fallback=.95), .0,1.),
        "counting_line_y2": _clamp(cfg.getfloat("app", "counting_line_y2", fallback=cfg.getfloat("app","counting_line_y",fallback=.55)), .0,1.),
        "counting_hysteresis_px": _clamp(cfg.getfloat("app", "counting_hysteresis_px", fallback=8), 1,40),
        "counting_stable_frames": max(2,min(cfg.getint("app", "counting_stable_frames", fallback=2),6)),
        "counting_min_travel_px": _clamp(cfg.getfloat("app", "counting_min_travel_px", fallback=15),3,80),
        "counting_max_gap_frames": max(1,min(cfg.getint("app", "counting_max_gap_frames", fallback=15),60)),
        "crossing_min_motion_px": max(0.5, cfg.getfloat("app", "crossing_min_motion_px", fallback=3.0)),
        "crossing_cooldown_frames": max(1, min(cfg.getint("app", "crossing_cooldown_frames", fallback=12), 300)),
        "crossing_x_tolerance": _clamp(cfg.getfloat("app", "crossing_x_tolerance", fallback=0.020), 0.005, 0.25),
        "live_preview": cfg.getboolean("app", "live_preview", fallback=True),
        "preview_stride": max(1, min(cfg.getint("app", "preview_stride", fallback=2), 30)),
        "video_realtime_playback": cfg.getboolean("app", "video_realtime_playback", fallback=True),
        "video_preview_max_fps": max(5, min(cfg.getint("app", "video_preview_max_fps", fallback=30), 60)),
        "camera_index": max(0, min(cfg.getint("app", "camera_index", fallback=0), 9)),
        "camera_width": max(320, min(cfg.getint("app", "camera_width", fallback=1280), 3840)),
        "camera_height": max(240, min(cfg.getint("app", "camera_height", fallback=720), 2160)),
        "camera_fps": max(5, min(cfg.getint("app", "camera_fps", fallback=30), 60)),
        "camera_size": _stride32(cfg.getint("app", "camera_size", fallback=640)),
        "anpr_quality_adaptive_ocr": cfg.getboolean("app", "anpr_quality_adaptive_ocr", fallback=True),
        "anpr_quality_image_mode": cfg.getboolean("app", "anpr_quality_image_mode", fallback=True),
        "anpr_quality_image_limit": max(1,min(50,cfg.getint("app", "anpr_quality_image_limit", fallback=20))),
        "anpr_enabled": cfg.getboolean("app", "anpr_enabled", fallback=True),
        "anpr_interval": max(1, min(cfg.getint("app", "anpr_interval", fallback=10), 120)),
        "anpr_max_reads_per_track": max(1, min(cfg.getint("app", "anpr_max_reads_per_track", fallback=6), 30)),
        "anpr_max_vehicles_per_frame": max(1, min(cfg.getint("app", "anpr_max_vehicles_per_frame", fallback=4), 20)),
        "anpr_min_vehicle_width": max(40, min(cfg.getint("app", "anpr_min_vehicle_width", fallback=90), 800)),
        "anpr_plate_conf": _clamp(cfg.getfloat("app", "anpr_plate_conf", fallback=0.25), 0.05, 0.90),
        "anpr_heuristic_fallback": cfg.getboolean("app", "anpr_heuristic_fallback", fallback=False),
        "anpr_ocr_conf": _clamp(cfg.getfloat("app", "anpr_ocr_conf", fallback=0.20), 0.05, 0.95),
        "anpr_plate_size": _stride32(cfg.getint("app", "anpr_plate_size", fallback=640), 320, 1280),
        "anpr_global_multi_enabled": cfg.getboolean("app", "anpr_global_multi_enabled", fallback=True),
        "anpr_global_plate_size": _stride32(cfg.getint("app", "anpr_global_plate_size", fallback=1280), 640, 1920),
        "anpr_global_max_plates": max(1,min(cfg.getint("app","anpr_global_max_plates",fallback=40),100)),
        "anpr_multi_tile_enabled": cfg.getboolean("app", "anpr_multi_tile_enabled", fallback=True),
        "anpr_multi_tile_min_side": max(800, min(cfg.getint("app", "anpr_multi_tile_min_side", fallback=1400), 6000)),
        "anpr_targeted_retry_enabled": cfg.getboolean("app", "anpr_targeted_retry_enabled", fallback=True),
        "anpr_targeted_retry_max": max(0, min(cfg.getint("app", "anpr_targeted_retry_max", fallback=5), 8)),
        "anpr_detector_repo": cfg.get("app", "anpr_detector_repo", fallback="Koushim/yolov8-license-plate-detection").strip(),
        "anpr_detector_filename": cfg.get("app", "anpr_detector_filename", fallback="best.pt").strip(),

        "anpr_local_model": cfg.get("app", "anpr_local_model", fallback="models/vn_license_plate.pt").strip(),
        "anpr_require_vietnam_pattern": cfg.getboolean("app", "anpr_require_vietnam_pattern", fallback=False),
        "anpr_min_consensus_reads": max(1, min(cfg.getint("app", "anpr_min_consensus_reads", fallback=2), 6)),
        "anpr_allow_single_high_confidence": cfg.getboolean("app", "anpr_allow_single_high_confidence", fallback=False),
        "anpr_high_conf_single_read": _clamp(cfg.getfloat("app", "anpr_high_conf_single_read", fallback=0.82), 0.40, 0.99),
        "anpr_quality_min": max(0.0, min(cfg.getfloat("app", "anpr_quality_min", fallback=28.0), 500.0)),
        "compute_device": cfg.get("app", "compute_device", fallback="auto").strip().lower(),
        "half_on_cuda": cfg.getboolean("app", "half_on_cuda", fallback=True),
        "ocr_async": cfg.getboolean("app", "ocr_async", fallback=True),
        "ocr_workers": max(1, min(cfg.getint("app", "ocr_workers", fallback=1), 4)),
        "ocr_gpu": cfg.get("app", "ocr_gpu", fallback="auto").strip().lower(),
        "anpr_super_resolution": cfg.getboolean("app", "anpr_super_resolution", fallback=True),
        "anpr_sr_scale": max(2, min(cfg.getint("app", "anpr_sr_scale", fallback=3), 4)),
        "performance_profile": cfg.get("app", "performance_profile", fallback="auto").strip().lower(),
        "cpu_video_size": _stride32(cfg.getint("app", "cpu_video_size", fallback=640)),
        "cuda_video_size": _stride32(cfg.getint("app", "cuda_video_size", fallback=960)),
        "cpu_inference_stride": max(1, min(cfg.getint("app", "cpu_inference_stride", fallback=2), 6)),
        "cuda_inference_stride": max(1, min(cfg.getint("app", "cuda_inference_stride", fallback=1), 4)),
        "cpu_camera_size": _stride32(cfg.getint("app", "cpu_camera_size", fallback=640)),
        "cuda_camera_size": _stride32(cfg.getint("app", "cuda_camera_size", fallback=640)),
        "cpu_camera_inference_stride": max(1, min(cfg.getint("app", "cpu_camera_inference_stride", fallback=2), 6)),
        "cuda_camera_inference_stride": max(1, min(cfg.getint("app", "cuda_camera_inference_stride", fallback=1), 4)),
        "cpu_anpr_interval": max(1, min(cfg.getint("app", "cpu_anpr_interval", fallback=20), 120)),
        "cuda_anpr_interval": max(1, min(cfg.getint("app", "cuda_anpr_interval", fallback=10), 120)),
        "cpu_anpr_max_vehicles_per_frame": max(1, min(cfg.getint("app", "cpu_anpr_max_vehicles_per_frame", fallback=1), 20)),
        "cuda_anpr_max_vehicles_per_frame": max(1, min(cfg.getint("app", "cuda_anpr_max_vehicles_per_frame", fallback=3), 20)),
        "cpu_anpr_plate_size": _stride32(cfg.getint("app", "cpu_anpr_plate_size", fallback=416), 320, 1280),
        "cuda_anpr_plate_size": _stride32(cfg.getint("app", "cuda_anpr_plate_size", fallback=512), 320, 1280),
        "ocr_max_pending": max(1, min(cfg.getint("app", "ocr_max_pending", fallback=2), 12)),
        "anpr_fast_ocr": cfg.getboolean("app", "anpr_fast_ocr", fallback=True),
        "anpr_max_candidates_cpu": max(1, min(cfg.getint("app", "anpr_max_candidates_cpu", fallback=2), 4)),
        "anpr_early_accept_cpu": cfg.getboolean("app", "anpr_early_accept_cpu", fallback=True),
        "anpr_sr_on_cpu": cfg.getboolean("app", "anpr_sr_on_cpu", fallback=False),
        "image_anpr_high_accuracy": cfg.getboolean("app", "image_anpr_high_accuracy", fallback=True),
        "draw_filtered_boxes_only": cfg.getboolean("app", "draw_filtered_boxes_only", fallback=True),
        "containment_iou": _clamp(cfg.getfloat("app", "containment_iou", fallback=0.84), 0.55, 0.99),
        "display_duplicate_iou": _clamp(cfg.getfloat("app", "display_duplicate_iou", fallback=0.68), 0.40, 0.95),
        "display_containment": _clamp(cfg.getfloat("app", "display_containment", fallback=0.86), 0.60, 0.99),
        "min_box_area_ratio": _clamp(cfg.getfloat("app", "min_box_area_ratio", fallback=0.00008), 0.0, 0.02),
        "stable_class_hits": max(1, min(cfg.getint("app", "stable_class_hits", fallback=3), 12)),
        "anpr_consensus_strength": _clamp(cfg.getfloat("app", "anpr_consensus_strength", fallback=0.64), 0.40, 0.95),
        "anpr_plate_box_ttl": max(0, min(cfg.getint("app", "anpr_plate_box_ttl", fallback=4), 30)),
        "auto_expand_preview_on_detect": cfg.getboolean("app", "auto_expand_preview_on_detect", fallback=False),
        "maximize_on_start": cfg.getboolean("app", "maximize_on_start", fallback=True),
        "lane_detection_enabled": cfg.getboolean("app", "lane_detection_enabled", fallback=True),
        "violation_occupancy_enabled": cfg.getboolean("app", "violation_occupancy_enabled", fallback=False),
        "violation_rider_overlap": _clamp(cfg.getfloat("app", "violation_rider_overlap", fallback=.32), .10, .90),
        "violation_min_consecutive": max(2, min(cfg.getint("app", "violation_min_consecutive", fallback=3), 30)),
        "violation_helmet_enabled": cfg.getboolean("app", "violation_helmet_enabled", fallback=False),
        "violation_helmet_model": cfg.get("app", "violation_helmet_model", fallback="models/helmet.pt"),
        "violation_helmet_conf": _clamp(cfg.getfloat("app", "violation_helmet_conf", fallback=.45), .1, .95),
        "violation_helmet_imgsz": _stride32(cfg.getint("app", "violation_helmet_imgsz", fallback=832)),
        "violation_helmet_stride": max(1, min(cfg.getint("app", "violation_helmet_stride", fallback=10), 60)),
        "violation_helmet_min_hits": max(2, min(cfg.getint("app", "violation_helmet_min_hits", fallback=3), 12)),
        # V47 optional phone-use detection; never treat COCO 'cell phone' as proof.
        "phone_use_enabled": cfg.getboolean("app", "phone_use_enabled", fallback=False),
        "phone_use_model": cfg.get("app", "phone_use_model", fallback="models/phone_use.pt").strip(),
        "phone_use_conf": _clamp(cfg.getfloat("app", "phone_use_conf", fallback=0.50), 0.10, 0.95),
        "phone_use_imgsz": _stride32(cfg.getint("app", "phone_use_imgsz", fallback=832), 320, 1280),
        "phone_use_stride": max(1, min(cfg.getint("app", "phone_use_stride", fallback=8), 120)),
        "traffic_sign_enabled": cfg.getboolean("app", "traffic_sign_enabled", fallback=False),
        "traffic_sign_model": cfg.get("app", "traffic_sign_model", fallback="models/traffic_signs.pt").strip(),
        "traffic_sign_conf": _clamp(cfg.getfloat("app", "traffic_sign_conf", fallback=0.4), 0.10, 0.95),
        "traffic_sign_imgsz": _stride32(cfg.getint("app", "traffic_sign_imgsz", fallback=960), 320, 1920),
        "traffic_sign_stride": max(1, min(cfg.getint("app", "traffic_sign_stride", fallback=5), 60)),
        "lane_roi_top": _clamp(cfg.getfloat("app", "lane_roi_top", fallback=0.42), 0.25, 0.75),
        "lane_smoothing": _clamp(cfg.getfloat("app", "lane_smoothing", fallback=0.72), 0.0, 0.95),
        "lane_frame_stride": max(1, min(cfg.getint("app", "lane_frame_stride", fallback=3), 10)),
        "anpr_geometry_min_score": _clamp(cfg.getfloat("app", "anpr_geometry_min_score", fallback=0.18), 0.0, 1.0),
        "anpr_unique_plate_owner": cfg.getboolean("app", "anpr_unique_plate_owner", fallback=True),
        "anpr_static_min_ocr_conf": _clamp(cfg.getfloat("app", "anpr_static_min_ocr_conf", fallback=0.42), 0.05, 0.95),
        "smart_track_dedup_enabled": cfg.getboolean("app", "smart_track_dedup_enabled", fallback=True),
        "smart_anpr_priority_enabled": cfg.getboolean("app", "smart_anpr_priority_enabled", fallback=True),
        "smart_image_retry_enabled": cfg.getboolean("app", "smart_image_retry_enabled", fallback=True),
        "smart_image_max_pixels": max(1000000, min(cfg.getint("app", "smart_image_max_pixels", fallback=12000000), 32000000)),
    }


def get_sql_settings() -> dict:
    cfg = load_config()
    section = cfg["sqlserver"]
    trusted = section.get("trusted_connection", "yes").strip().lower() in {
        "1", "true", "yes", "y", "on"
    }
    return {
        "server": section.get("server", r"localhost\SQLEXPRESS").strip(),
        "database": section.get("database", "yolo_traffic").strip(),
        "trusted_connection": trusted,
        "username": section.get("username", "").strip(),
        "password": section.get("password", ""),
    }
