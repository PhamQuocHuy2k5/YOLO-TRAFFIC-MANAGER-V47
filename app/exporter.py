from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from .config import OUTPUT_DIR


def export_summary_csv(
    summary: dict[str, dict[str, float | int]],
    source_name: str,
) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"thong_ke_{timestamp}.csv"

    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Nguồn dữ liệu", source_name])
        writer.writerow(["Thời gian xuất", datetime.now().strftime("%d/%m/%Y %H:%M:%S")])
        writer.writerow([])
        writer.writerow(["Loại đối tượng", "Số lượng", "Độ tin cậy trung bình"])
        for name, data in sorted(
            summary.items(), key=lambda item: int(item[1].get("count", 0)), reverse=True
        ):
            writer.writerow([
                name,
                int(data.get("count", 0)),
                round(float(data.get("avg_conf", 0.0)), 4),
            ])

    return str(path)
