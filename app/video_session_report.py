"""Structured, auditable per-video summaries (no fabricated counts).

`stable_tracks` estimates unique tracked IDs, not unique physical road users.
`line_crossings` represents events across a configured line. Both may contain
tracking errors. These values must never be substituted for one another.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def describe_video_counts(summary: Mapping[str, Mapping[str, Any]], method: str) -> str:
    counts = {name: int(info.get("count", 0)) for name, info in summary.items()}
    people = counts.get("Người", 0)
    vehicles = sum(count for name, count in counts.items() if name in {
        "Ô tô", "Xe máy", "Xe tải", "Xe buýt", "Xe đạp"
    })
    labels = {"unique_tracks": "track ổn định", "camera_unique_tracks": "track ổn định",
              "max_concurrent_fallback": "đối tượng đồng thời ước lượng",
              "camera_concurrent_fallback": "đối tượng đồng thời ước lượng"}
    label = labels.get(method, "lượt ghi nhận (chưa xác định phương pháp)")
    breakdown = ", ".join(f"{name}: {count}" for name, count in sorted(counts.items()))
    return (f"Video ghi nhận {people + vehicles} {label}: {people} người và "
            f"{vehicles} phương tiện" + (f" ({breakdown})" if breakdown else "") + ".")


def write_video_session_report(
    output_video: str | Path,
    source_video: str | Path,
    summary: Mapping[str, Mapping[str, Any]],
    events: list[Mapping[str, Any]],
    analytics: Mapping[str, Any],
    track_records: list[Mapping[str, Any]] | None = None,
    plate_records: list[Mapping[str, Any]] | None = None,
) -> tuple[Path, Path, Path]:
    """Write JSON and CSV next to output video. Never invent a ground-truth accuracy.

    Results are per processed session. Only valid stable-track summaries are counted
    as tracked objects. Crossings are stored separately.
    """
    output = Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output.with_name(output.stem + "_thong_ke.json")
    csv_path = output.with_name(output.stem + "_thong_ke.csv")
    excel_path = output.with_name(output.stem + "_thong_ke.xlsx")
    clean_counts = {
        str(name): {"count": max(0, int(info.get("count", 0))),
                    "avg_confidence": round(float(info.get("avg_conf", 0.0)), 4)}
        for name, info in summary.items()
    }
    event_counts = Counter(str(event.get("class_name", "Chưa phân loại")) for event in events)
    vehicle_names = {"Ô tô", "Xe máy", "Xe tải", "Xe buýt", "Xe đạp"}
    vehicle_total = sum(v["count"] for n, v in clean_counts.items() if n in vehicle_names)
    person_total = clean_counts.get("Người", {}).get("count", 0)
    plates = list(plate_records or [])
    report = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_video": str(source_video),
        "output_video": str(output),
        "status": "stopped" if analytics.get("stopped_early") else "completed",
        "count_method": str(analytics.get("method", "unknown")),
        "count_method_description": (
            "Số ID track vượt ngưỡng ổn định, có thể đếm trùng khi đổi ID."
            if analytics.get("method") in {"unique_tracks", "camera_unique_tracks"} else
            "Ước lượng số đối tượng đồng thời lớn nhất; không phải lưu lượng."
            if analytics.get("method") in {"max_concurrent_fallback", "camera_concurrent_fallback"}
            else "Phương pháp đếm chưa xác định; không kết luận số xe duy nhất."
        ),
        "processed_frames": int(analytics.get("processed_frames", 0)),
        "input_fps": float(analytics.get("video_fps", 0.0)),
        "processed_video_seconds": float(analytics.get("processed_seconds", 0.0)),
        "counts_by_class": clean_counts,
        "total_count": sum(v["count"] for v in clean_counts.values()),
        "total_vehicles": vehicle_total,
        "total_people": person_total,
        "total_other_classes": sum(v["count"] for n, v in clean_counts.items()
                                   if n not in vehicle_names and n != "Người"),
        "license_plates": plates,
        "readable_plates_count": sum(bool(str(p.get("plate_text", "")).strip()) and
                                    str(p.get("plate_text", "")).strip().casefold() not in
                                    {"không đọc được", "khong doc duoc", "unknown", "none"}
                                    for p in plates),
        "crossing_events_count": len(events),
        "crossing_by_class": dict(sorted(event_counts.items())),
        "direction_counts": dict(analytics.get("direction_counts", {})),
        "tracks": list(track_records or []),
        "crossing_events": list(events),
        "review_only_suspected_events": list(analytics.get("suspected_events", [])),
        "review_only_suspected_count": int(analytics.get("suspected_events_count", 0)),
        "narrative": describe_video_counts(summary, str(analytics.get("method", "unknown"))),
        "limitations": [
            "Confidence không phải độ chính xác (Accuracy).",
            "Track ID có thể bị đổi khi che khuất; số track không phải số cá thể thật đã kiểm chứng.",
            "Lượt qua vạch khác số track và khác số phương tiện có mặt trong khung hình.",
            "Chỉ số Precision/Recall/mAP cần bộ dữ liệu gán nhãn độc lập.",
        ],
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Loại đối tượng", "Số theo phương pháp báo cáo", "Confidence TB", "Lượt qua vạch", "Phương pháp"])
        for name in sorted(set(clean_counts) | set(event_counts)):
            data = clean_counts.get(name, {})
            writer.writerow([name, data.get("count", 0), data.get("avg_confidence", 0), event_counts.get(name, 0), report["count_method"]])
        writer.writerow(["TỔNG", report["total_count"], "", len(events), report["count_method"]])
    # XLSX is optional during runtime packaging; the caller handles missing xlsxwriter.
    import xlsxwriter
    wb = xlsxwriter.Workbook(str(excel_path))
    try:
        main = wb.add_worksheet("Tổng quan")
        details = wb.add_worksheet("Theo dõi")
        events_sheet = wb.add_worksheet("Qua vạch")
        review_sheet = wb.add_worksheet("Nghi vấn - cần xem")
        plate_sheet = wb.add_worksheet("Biển số")
        plate_sheet.set_column("A:A", 13)
        plate_sheet.set_column("B:D", 24)
        plate_sheet.set_column("E:G", 19)
        plate_sheet.write_row(0, 0, ["Track ID", "Loại xe", "Biển số OCR", "Màu nền", "Tin cậy biển", "Tin cậy OCR", "Đồng thuận OCR"],
                              wb.add_format({"bold": True, "bg_color": "#1768AC", "font_color": "white"}))
        for idx, plate in enumerate(plates, 1):
            plate_sheet.write_row(idx, 0, [plate.get("track_id", ""), str(plate.get("vehicle_type", "")),
                str(plate.get("plate_text", "Không đọc được")) or "Không đọc được",
                str(plate.get("plate_color", "Không xác định")),
                float(plate.get("plate_confidence", 0.0)),
                float(plate.get("ocr_confidence", 0.0)),
                float(plate.get("consensus_strength", 0.0))])
        plate_sheet.freeze_panes(1, 0)
        review_sheet.set_column("A:A", 25)
        review_sheet.set_column("B:B", 47)
        review_sheet.set_column("C:E", 17)
        review_sheet.set_column("F:F", 66)
        review_sheet.write_row(0, 0, ["Loại", "Mô tả", "Track ID", "Frame", "Trạng thái", "Ảnh minh chứng"],
                               wb.add_format({"bold": True, "bg_color": "#AA6226", "font_color": "white"}))
        for idx, entry in enumerate(report["review_only_suspected_events"], 1):
            review_sheet.write_row(idx, 0, [str(entry.get("type", "")), str(entry.get("label", "")),
                entry.get("track_id", ""), entry.get("frame_index", ""),
                str(entry.get("status", "can_xac_minh")), str(entry.get("evidence_image", ""))])
        navy, blue, teal = "#11243C", "#1768AC", "#DDF3F0"
        title_fmt = wb.add_format({"bold": True, "font_size": 18, "font_color": "white", "bg_color": navy, "valign": "vcenter"})
        header_fmt = wb.add_format({"bold": True, "bg_color": blue, "font_color": "white", "border": 0})
        label_fmt = wb.add_format({"bg_color": "#F0F5FA", "font_color": navy})
        num_fmt = wb.add_format({"num_format": "0", "bg_color": "#F0F5FA"})
        main.set_column("A:A", 23)
        main.set_column("B:B", 25)
        main.set_column("C:C", 20)
        main.set_column("D:D", 19)
        main.set_column("F:N", 12)
        main.set_row(0, 32)
        main.merge_range("A1:D1", "YOLO TRAFFIC | BÁO CÁO PHÂN TÍCH VIDEO", title_fmt)
        main.write("A3", "Video nguồn", header_fmt)
        main.write("B3", str(source_video))
        main.write("A4", "Phương pháp", header_fmt)
        main.write("B4", report["count_method"])
        main.write("A5", "Trạng thái", header_fmt)
        main.write("B5", report["status"])
        main.write("A6", "Tổng theo dõi", header_fmt)
        main.write_number("B6", report["total_count"])
        main.write("A7", "Lượt qua vạch", header_fmt)
        main.write_number("B7", len(events))
        main.write("C6", "Phương tiện", header_fmt)
        main.write_number("D6", vehicle_total)
        main.write("C7", "Người", header_fmt)
        main.write_number("D7", person_total)
        main.write("A9", "Loại đối tượng", header_fmt)
        main.write("B9", "Số theo dõi", header_fmt)
        main.write("C9", "Tin cậy trung bình", header_fmt)
        main.write("D9", "Lượt qua vạch", header_fmt)
        names = sorted(set(clean_counts) | set(event_counts))
        for i, name in enumerate(names, 9):
            info = clean_counts.get(name, {})
            main.write(i, 0, name, label_fmt)
            main.write_number(i, 1, int(info.get("count", 0)), num_fmt)
            main.write_number(i, 2, float(info.get("avg_confidence", 0)), wb.add_format({"num_format": "0.0%", "bg_color": "#F0F5FA"}))
            main.write_number(i, 3, int(event_counts.get(name, 0)), num_fmt)
        if names:
            chart = wb.add_chart({"type": "column"})
            chart.add_series({"name": "Số theo dõi", "categories": ["Tổng quan", 9, 0, 8+len(names), 0],
                              "values": ["Tổng quan", 9, 1, 8+len(names), 1], "fill": {"color": blue}})
            chart.set_title({"name": "Phân loại đối tượng trong video"})
            chart.set_y_axis({"name": "Số lượng", "major_gridlines": {"visible": True}})
            chart.set_legend({"none": True})
            main.insert_chart("F3", chart, {"x_scale": 1.5, "y_scale": 1.3})
        row = max(12, 11 + len(names))
        main.merge_range(row, 0, row+1, 3, report["narrative"], wb.add_format({"text_wrap": True, "valign": "vcenter", "bg_color": teal}))
        main.write(row+3, 0, "LƯU Ý", header_fmt)
        for i, item in enumerate(report["limitations"], row+4):
            main.merge_range(i, 0, i, 3, item, wb.add_format({"text_wrap": True, "font_color": "#8D3B35"}))
        main.freeze_panes(9, 0)
        details.set_column("A:A", 12)
        details.set_column("B:B", 20)
        details.set_column("C:F", 18)
        details.write_row(0, 0, ["Track ID", "Loại", "Frame xuất hiện", "Frame đầu", "Frame cuối", "Tin cậy TB"], header_fmt)
        for r, rec in enumerate(track_records or [], 1):
            details.write_row(r, 0, [rec.get("track_id", ""), rec.get("class_name", ""),
                                     rec.get("frames_seen", 0), rec.get("first_frame", 0),
                                     rec.get("last_frame", 0), rec.get("avg_confidence", 0)])
        events_sheet.set_column("A:E", 20)
        events_sheet.write_row(0, 0, ["Track ID", "Loại", "Hướng", "Frame", "Tin cậy"], header_fmt)
        for r, event in enumerate(events, 1):
            events_sheet.write_row(r, 0, [event.get("track_id", ""), event.get("class_name", ""),
                                           event.get("direction", ""), event.get("frame_index", 0),
                                           event.get("confidence", 0)])
    finally:
        wb.close()
    return json_path, csv_path, excel_path
