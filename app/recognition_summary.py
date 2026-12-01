"""Diễn giải kết quả nhận diện; phân biệt số đối tượng, track và lượt qua vạch."""
from __future__ import annotations
from collections import Counter
from typing import Mapping, Any

PERSON_LABELS = frozenset({"person", "people", "pedestrian", "người", "nguoi", "người đi bộ"})
VEHICLE_NAMES = {
    "car": "ô tô", "ô tô": "ô tô", "ô tô con": "ô tô", "xe hơi": "ô tô",
    "motorcycle": "xe máy", "motorbike": "xe máy", "xe máy": "xe máy", "xe mô tô": "xe máy",
    "truck": "xe tải", "xe tải": "xe tải",
    "bus": "xe buýt", "xe buýt": "xe buýt",
    "bicycle": "xe đạp", "xe đạp": "xe đạp",
}
METHOD_LABELS = {
    "line_crossing": "số lượt qua vạch đếm",
    "camera_line_crossing": "số lượt qua vạch đếm",
    "unique_tracks": "số track ổn định trong phiên",
    "camera_unique_tracks": "số track ổn định trong phiên",
    "max_concurrent_fallback": "số đối tượng đồng thời lớn nhất ước lượng theo lớp",
    "camera_concurrent_fallback": "số đối tượng đồng thời lớn nhất ước lượng theo lớp",
}

def recognition_breakdown(counts: Mapping[str, Any]) -> dict:
    vehicles: Counter[str] = Counter()
    people = 0
    other = 0
    for label, raw in counts.items():
        name = str(label).strip().casefold()
        qty = max(0, int(raw or 0))
        if name in PERSON_LABELS:
            people += qty
        elif name in VEHICLE_NAMES:
            vehicles[VEHICLE_NAMES[name]] += qty
        else:
            other += qty
    return {"people": people, "vehicles": sum(vehicles.values()), "other": other,
            "total": people + sum(vehicles.values()) + other, "vehicle_types": vehicles}

def recognition_narrative(counts: Mapping[str, Any], source_type: str = "image", method: str | None = None) -> str:
    info = recognition_breakdown(counts)
    if source_type == "image":
        unit = "đối tượng trong ảnh"
        prefix = "Đã phát hiện"
    else:
        unit = METHOD_LABELS.get(str(method), "lượt ghi nhận theo phương pháp chưa xác định")
        prefix = "Hệ thống ghi nhận"
    if info["total"] == 0:
        return f"Không có {unit} phù hợp với cấu hình nhận diện."
    phrase = f"{prefix} {info['total']} {unit}, gồm {info['people']} người và {info['vehicles']} phương tiện"
    if info['other']:
        phrase += f", cùng {info['other']} đối tượng khác/chưa phân loại"
    phrase += "."
    vehicles = info['vehicle_types']
    if vehicles:
        ordered = ["ô tô", "xe máy", "xe tải", "xe buýt", "xe đạp"]
        details = [f"{vehicles[name]} {name}" for name in ordered if vehicles.get(name)]
        details.extend(f"{n}: {q}" for n,q in sorted(vehicles.items()) if n not in ordered)
        phrase += " Trong đó có " + ", ".join(details) + "."
    if source_type != "image":
        if method in ("line_crossing", "camera_line_crossing"):
            phrase += " Đây là số lượt qua vạch, không phải số cá thể duy nhất."
        elif method in ("unique_tracks", "camera_unique_tracks"):
            phrase += " Đây là số track ổn định, có thể đổi ID khi che khuất."
        elif method in ("max_concurrent_fallback", "camera_concurrent_fallback"):
            phrase += " Đây là ước lượng đồng thời, không phải lưu lượng đi qua."
        else:
            phrase += " Chưa xác định phương pháp đếm; không suy diễn số cá thể duy nhất."
    return phrase
