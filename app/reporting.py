from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .config import OUTPUT_DIR
from .recognition_summary import recognition_breakdown, recognition_narrative


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "strftime"):
        return value.strftime("%d/%m/%Y %H:%M:%S")
    return str(value)


def _range_label(start_dt: datetime, end_dt: datetime) -> str:
    end_display = end_dt - timedelta(seconds=1)
    return f"{start_dt:%d/%m/%Y} - {end_display:%d/%m/%Y}"


def _build_summary(bundle: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    sessions = bundle.get("sessions", [])
    details = bundle.get("details", [])
    plates = bundle.get("plates", [])
    events = bundle.get("events", [])

    class_counts: Counter[str] = Counter()
    weighted_conf: defaultdict[str, float] = defaultdict(float)
    weighted_qty: defaultdict[str, int] = defaultdict(int)
    for row in details:
        name = str(row.get("class_name") or "Không xác định")
        qty = int(row.get("quantity", 0) or 0)
        conf = float(row.get("avg_confidence", 0.0) or 0.0)
        class_counts[name] += qty
        weighted_conf[name] += conf * max(qty, 1)
        weighted_qty[name] += max(qty, 1)

    avg_by_class = {
        name: weighted_conf[name] / weighted_qty[name] if weighted_qty[name] else 0.0
        for name in class_counts
    }
    plate_colors = Counter(str(x.get("plate_color") or "Không xác định") for x in plates)
    plate_categories = Counter(str(x.get("plate_category") or "Không xác định") for x in plates)
    directions = Counter(str(x.get("direction") or "Không xác định") for x in events)

    total_qty = sum(class_counts.values())
    weighted_total_conf = sum(
        float(row.get("avg_confidence", 0.0) or 0.0) * max(int(row.get("quantity", 0) or 0), 1)
        for row in details
    )
    weighted_total_qty = sum(max(int(row.get("quantity", 0) or 0), 1) for row in details)
    overall_avg_conf = weighted_total_conf / weighted_total_qty if weighted_total_qty else 0.0

    return {
        "session_count": len(sessions),
        "total_objects": total_qty,
        "plate_count": len(plates),
        "event_count": len(events),
        "overall_avg_conf": overall_avg_conf,
        "class_counts": class_counts,
        "avg_by_class": avg_by_class,
        "plate_colors": plate_colors,
        "plate_categories": plate_categories,
        "directions": directions,
    }


def _build_trend(
    bundle: dict[str, list[dict[str, Any]]], start_dt: datetime, end_dt: datetime
) -> tuple[list[dict[str, Any]], str]:
    span_days = max((end_dt - start_dt).total_seconds() / 86400.0, 0.01)
    if span_days <= 2:
        granularity = "Theo giờ"
        def bucket(dt: datetime) -> datetime:
            return dt.replace(minute=0, second=0, microsecond=0)
        def label(dt: datetime) -> str:
            return dt.strftime("%d/%m %Hh")
    elif span_days <= 62:
        granularity = "Theo ngày"
        def bucket(dt: datetime) -> datetime:
            return dt.replace(hour=0, minute=0, second=0, microsecond=0)
        def label(dt: datetime) -> str:
            return dt.strftime("%d/%m")
    else:
        granularity = "Theo tháng"
        def bucket(dt: datetime) -> datetime:
            return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        def label(dt: datetime) -> str:
            return dt.strftime("%m/%Y")

    counts: defaultdict[datetime, int] = defaultdict(int)
    sessions = bundle.get("sessions", [])
    for row in sessions:
        dt = row.get("created_at")
        if isinstance(dt, datetime):
            counts[bucket(dt)] += int(row.get("total_objects", 0) or 0)

    if not counts:
        # Fallback từ detection_details nếu bundle không có sessions.
        seen: defaultdict[tuple[datetime, int], int] = defaultdict(int)
        for row in bundle.get("details", []):
            dt = row.get("created_at")
            if isinstance(dt, datetime):
                key = (bucket(dt), int(row.get("detection_id", 0) or 0))
                seen[key] += int(row.get("quantity", 0) or 0)
        for (period, _), qty in seen.items():
            counts[period] += qty

    rows: list[dict[str, Any]] = []
    prev: int | None = None
    for period in sorted(counts):
        total = int(counts[period])
        delta = 0 if prev is None else total - prev
        delta_pct = None if prev in (None, 0) else delta / prev
        rows.append({
            "period": period,
            "label": label(period),
            "total": total,
            "delta": delta,
            "delta_pct": delta_pct,
        })
        prev = total
    return rows, granularity


def _trend_status(trend: list[dict[str, Any]]) -> tuple[str, float | None]:
    if len(trend) < 2:
        return "Chưa đủ dữ liệu", None
    pct = trend[-1].get("delta_pct")
    if pct is None:
        return "Ổn định", None
    pct = float(pct)
    if pct > 0.005:
        return "Tăng", pct
    if pct < -0.005:
        return "Giảm", pct
    return "Ổn định", pct


# Các chỉ số sau tổng hợp bản ghi nhận diện, KHÔNG suy diễn số cá thể duy nhất.
_PERSON_LABELS = {"person", "people", "pedestrian", "người", "nguoi", "người đi bộ"}
_VEHICLE_LABELS = {"car", "motorcycle", "motorbike", "bus", "truck", "bicycle", "ô tô", "ô tô con", "xe hơi", "xe máy", "xe mô tô", "xe buýt", "xe tải", "xe đạp"}


def _digital_insights(bundle: dict[str, list[dict[str, Any]]], summary: dict[str, Any],
                      trend: list[dict[str, Any]], start_dt: datetime, end_dt: datetime) -> dict[str, Any]:
    classes = summary["class_counts"]
    people = sum(int(n) for k, n in classes.items() if str(k).strip().casefold() in _PERSON_LABELS)
    vehicles = sum(int(n) for k, n in classes.items() if str(k).strip().casefold() in _VEHICLE_LABELS)
    other = max(0, int(summary["total_objects"]) - people - vehicles)
    ranked = classes.most_common(4)
    leading = ", ".join(f"{name}: {int(qty):,}" for name, qty in ranked) if ranked else "chưa có bản ghi phân loại"
    no_data = not any(bundle.get(k) for k in ("sessions", "details", "plates", "events"))
    invalid_time = sum(1 for category in ("sessions", "details", "plates", "events")
                       for rec in bundle.get(category, []) if not isinstance(rec.get("created_at"), datetime))
    missing_labels = sum(1 for rec in bundle.get("details", []) if not str(rec.get("class_name") or "").strip())
    missing_plates = sum(1 for rec in bundle.get("plates", []) if not str(rec.get("plate_text") or "").strip())
    counters = {
        "Số người (lượt ghi nhận)": people,
        "Số phương tiện (lượt ghi nhận)": vehicles,
        "Nhóm khác/chưa phân loại": other,
        "Bản ghi thiếu thời gian": invalid_time,
        "Chi tiết thiếu nhãn": missing_labels,
        "Kết quả biển số thiếu ký tự": missing_plates,
    }
    if no_data:
        paragraphs = [
            "Chưa có bản ghi trong kỳ được chọn. Không đủ cơ sở để kết luận về lưu lượng giao thông.",
            "Chưa thể xác định cơ cấu người và phương tiện; cần ghi nhận thêm dữ liệu và kiểm tra kết nối SQL Server.",
        ]
    else:
        paragraphs = [
            f"Trong kỳ {_range_label(start_dt, end_dt)}, hệ thống lưu {summary['session_count']:,} phiên nhận diện, "
            f"{summary['total_objects']:,} lượt đối tượng từ bảng chi tiết, {summary['plate_count']:,} kết quả biển số "
            f"và {summary['event_count']:,} bản ghi sự kiện qua vạch.",
            f"Trong các lượt đối tượng có {vehicles:,} lượt thuộc nhóm phương tiện, {people:,} lượt thuộc nhóm người "
            f"và {other:,} lượt khác/chưa phân loại. Các lớp nổi bật: {leading}.",
        ]
        if len(trend) >= 2:
            previous, current = trend[-2], trend[-1]
            paragraphs.append(f"Hai kỳ có dữ liệu gần nhất: {previous['label']} ghi {previous['total']:,} lượt; "
                              f"{current['label']} ghi {current['total']:,} lượt. Đây là so sánh các kỳ có bản ghi, "
                              "không kết luận xu hướng cho những kỳ trống dữ liệu.")
        if invalid_time or missing_labels or missing_plates:
            paragraphs.append(f"Cần rà soát chất lượng dữ liệu: {invalid_time} bản ghi thiếu thời gian, "
                              f"{missing_labels} chi tiết thiếu nhãn, {missing_plates} kết quả biển số rỗng.")
        else:
            paragraphs.append("Các trường thời gian, nhãn chi tiết và ký tự biển số không phát hiện giá trị rỗng "
                              "trong các bản ghi được xuất; điều này chưa xác nhận tính đúng của kết quả AI.")
    if not no_data:
        paragraphs.insert(1, recognition_narrative(classes, source_type="archive"))
    paragraphs.append("Lưu ý phương pháp: số lượt phát hiện trong dữ liệu phiên không phải số xe/người duy nhất "
                      "hoặc số lượt thực sự qua vạch. Confidence KHÔNG phải tỷ lệ nhận diện đúng (Accuracy), Precision, Recall hay mAP.")
    paragraphs.append("Phục vụ chuyển đổi số: mỗi phiên có thể truy vết nguồn và thời gian ở các sheet chi tiết; "
                      "dùng tệp JSON cho tích hợp hệ thống khác và đối soát dữ liệu gốc.")
    return {"counters": counters, "paragraphs": paragraphs, "empty": no_data}


def export_report_json(bundle: dict[str, list[dict[str, Any]]], start_dt: datetime, end_dt: datetime) -> str:
    """Xuất JSON UTF-8 có metadata và dữ liệu gốc để tích hợp nội bộ; không gọi API mạng."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"BaoCao_Nhom2_DuLieuSo_{start_dt:%Y%m%d}_{(end_dt-timedelta(days=1)):%Y%m%d}_{stamp}.json"
    summary = _build_summary(bundle)
    trend, granularity = _build_trend(bundle, start_dt, end_dt)
    digital = _digital_insights(bundle, summary, trend, start_dt, end_dt)
    payload = {
        "schema_version": "1.0", "report_name": "YOLO Traffic Manager - Nhóm 2",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "period": {"start": start_dt.isoformat(), "end_exclusive": end_dt.isoformat()},
        "definitions": {"object_count": "Lượt ghi nhận trong bảng chi tiết; có thể trùng đối tượng qua phiên",
                        "event_count": "Số bản ghi sự kiện đã lưu; không mặc nhiên là số xe duy nhất",
                        "confidence": "Điểm tin cậy dự đoán, không phải độ chính xác benchmark"},
        "summary": {"session_count": summary["session_count"], "total_objects": summary["total_objects"],
                    "plate_count": summary["plate_count"], "event_count": summary["event_count"],
                    "overall_avg_confidence": summary["overall_avg_conf"],
                    "class_counts": dict(summary["class_counts"])},
        "quality_counters": digital["counters"], "executive_narrative": digital["paragraphs"],
        "trend_granularity": granularity, "trend": trend,
        "records": {key: list(bundle.get(key, [])) for key in ("sessions", "details", "plates", "events")},
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=lambda x: x.isoformat() if isinstance(x, datetime) else str(x))
    return str(path)


def export_report_csv(
    bundle: dict[str, list[dict[str, Any]]], start_dt: datetime, end_dt: datetime
) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"bao_cao_{start_dt:%Y%m%d}_{(end_dt-timedelta(days=1)):%Y%m%d}_{stamp}.csv"
    summary = _build_summary(bundle)
    trend, granularity = _build_trend(bundle, start_dt, end_dt)
    digital = _digital_insights(bundle, summary, trend, start_dt, end_dt)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["YOLO TRAFFIC MANAGER - NHÓM 2 | BÁO CÁO TỔNG HỢP"])
        w.writerow(["Khoảng thời gian", _range_label(start_dt, end_dt)])
        w.writerow(["Thời gian xuất", datetime.now().strftime("%d/%m/%Y %H:%M:%S")])
        w.writerow([])
        w.writerow(["KPI", "Giá trị"])
        w.writerow(["Số phiên nhận diện", summary["session_count"]])
        w.writerow(["Tổng đối tượng", summary["total_objects"]])
        w.writerow(["Biển số nhận diện", summary["plate_count"]])
        w.writerow(["Sự kiện qua vạch", summary["event_count"]])
        w.writerow(["Confidence trung bình", f"{summary['overall_avg_conf']:.2%}"])
        w.writerow([])
        w.writerow(["DIỄN GIẢI ĐIỀU HÀNH (DỮ LIỆU THỰC)"])
        for sentence in digital["paragraphs"]:
            w.writerow([sentence])
        w.writerow([])
        w.writerow(["ĐỐI SOÁT CHẤT LƯỢNG DỮ LIỆU", "Giá trị"])
        for label, value in digital["counters"].items():
            w.writerow([label, value])
        w.writerow([])
        w.writerow(["THỐNG KÊ PHƯƠNG TIỆN"])
        w.writerow(["Loại", "Số lượng", "Confidence TB"])
        for name, qty in summary["class_counts"].most_common():
            w.writerow([name, qty, f"{summary['avg_by_class'].get(name, 0.0):.2%}"])
        w.writerow([])
        w.writerow([f"XU HƯỚNG ({granularity})"])
        w.writerow(["Thời điểm", "Tổng", "Tăng/Giảm", "% thay đổi"])
        for row in trend:
            pct = row["delta_pct"]
            w.writerow([row["label"], row["total"], row["delta"], "" if pct is None else f"{float(pct):.2%}"])
        w.writerow([])
        w.writerow(["BIỂN SỐ"])
        w.writerow(["ID phiên", "Track", "Loại xe", "Biển số", "Màu biển", "Nhóm biển", "Conf biển", "Conf OCR", "Thời gian"])
        for row in bundle.get("plates", []):
            w.writerow([
                row.get("detection_id"), row.get("track_id"), row.get("vehicle_type"),
                row.get("plate_text"), row.get("plate_color"), row.get("plate_category"),
                f"{float(row.get('plate_confidence', 0.0) or 0.0):.2%}",
                f"{float(row.get('ocr_confidence', 0.0) or 0.0):.2%}",
                _safe_text(row.get("created_at")),
            ])
    return str(path)


def export_report_excel(
    bundle: dict[str, list[dict[str, Any]]], start_dt: datetime, end_dt: datetime
) -> str:
    import xlsxwriter

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"BaoCao_Nhom2_PRO_{start_dt:%Y%m%d}_{(end_dt-timedelta(days=1)):%Y%m%d}_{stamp}.xlsx"
    summary = _build_summary(bundle)
    trend, granularity = _build_trend(bundle, start_dt, end_dt)
    trend_name, trend_pct = _trend_status(trend)
    digital = _digital_insights(bundle, summary, trend, start_dt, end_dt)

    wb = xlsxwriter.Workbook(str(path))
    wb.set_properties({
        "title": "YOLO Traffic Manager - Nhóm 2 - Báo cáo giao thông chuyên nghiệp",
        "subject": "Nhận diện phương tiện, ANPR Việt Nam và phân tích xu hướng",
        "author": "YOLO Traffic Manager - Nhóm 2",
        "company": "Nam Can Tho University",
    })

    c = {
        "navy": "#07111F", "navy2": "#0E1C2E", "navy3": "#11233A",
        "blue": "#2E7CF6", "cyan": "#22B7FF", "green": "#20D67A",
        "yellow": "#FFC436", "red": "#FF5964", "purple": "#7A45FF",
        "white": "#F4F8FF", "muted": "#93A7C2", "border": "#D8E3F0",
        "light": "#F5F8FC", "ink": "#172033",
    }
    fmt_title = wb.add_format({"bold": True, "font_size": 22, "font_color": c["white"], "bg_color": c["navy"], "align": "left", "valign": "vcenter"})
    fmt_sub = wb.add_format({"font_size": 10, "font_color": "#C9D8E8", "bg_color": c["navy"], "align": "left", "valign": "vcenter"})
    fmt_kpi_label = wb.add_format({"bold": True, "font_size": 9, "font_color": c["muted"], "bg_color": c["navy2"], "align": "center", "valign": "vcenter", "border": 1, "border_color": "#24435F"})
    fmt_kpi = wb.add_format({"bold": True, "font_size": 19, "font_color": c["white"], "bg_color": c["navy2"], "align": "center", "valign": "vcenter", "border": 1, "border_color": "#24435F"})
    fmt_kpi_up = wb.add_format({"bold": True, "font_size": 17, "font_color": c["green"], "bg_color": c["navy2"], "align": "center", "valign": "vcenter", "border": 1, "border_color": "#24435F"})
    fmt_kpi_down = wb.add_format({"bold": True, "font_size": 17, "font_color": c["red"], "bg_color": c["navy2"], "align": "center", "valign": "vcenter", "border": 1, "border_color": "#24435F"})
    fmt_section = wb.add_format({"bold": True, "font_size": 12, "font_color": c["white"], "bg_color": c["blue"], "align": "left", "valign": "vcenter"})
    fmt_header = wb.add_format({"bold": True, "font_color": c["white"], "bg_color": c["navy3"], "align": "center", "valign": "vcenter", "border": 1, "border_color": "#36506B", "text_wrap": True})
    fmt_text = wb.add_format({"font_color": c["ink"], "bg_color": "#FFFFFF", "border": 1, "border_color": c["border"], "valign": "vcenter"})
    fmt_center = wb.add_format({"font_color": c["ink"], "bg_color": "#FFFFFF", "border": 1, "border_color": c["border"], "align": "center", "valign": "vcenter"})
    fmt_pct = wb.add_format({"num_format": "0.0%", "font_color": c["ink"], "bg_color": "#FFFFFF", "border": 1, "border_color": c["border"], "align": "center"})
    fmt_delta = wb.add_format({"num_format": "+0;-0;0", "font_color": c["ink"], "bg_color": "#FFFFFF", "border": 1, "border_color": c["border"], "align": "center"})
    fmt_date = wb.add_format({"num_format": "dd/mm/yyyy hh:mm:ss", "font_color": c["ink"], "bg_color": "#FFFFFF", "border": 1, "border_color": c["border"], "align": "center"})
    fmt_note = wb.add_format({"font_size": 9, "font_color": c["muted"], "italic": True})

    # V30: Một trang tóm tắt dễ đọc, phân biệt người - phương tiện - loại xe.
    brief = wb.add_worksheet("Tóm tắt nhận diện")
    brief.hide_gridlines(2)
    brief.set_tab_color(c["green"])
    brief.set_column("A:A", 3); brief.set_column("B:B", 26); brief.set_column("C:C", 17)
    brief.set_column("D:D", 5); brief.set_column("E:L", 14)
    brief.merge_range("B2:L3", "TÓM TẮT KẾT QUẢ NHẬN DIỆN", fmt_title)
    brief.merge_range("B4:L4", f"Kỳ báo cáo: {_range_label(start_dt, end_dt)} • Dữ liệu đã lưu trên SQL Server", fmt_sub)
    brief.merge_range("B6:L6", "DIỄN GIẢI TỰ ĐỘNG", fmt_section)
    short_note = recognition_narrative(summary["class_counts"], source_type="archive") if summary["total_objects"] else "Chưa có bản ghi phát hiện trong kỳ báo cáo."
    note_fmt = wb.add_format({"font_name":"Arial", "font_size":11, "text_wrap":True,
                              "valign":"vcenter", "bg_color":"#EDF5FF", "font_color":c["ink"],
                              "border":1,"border_color":c["border"]})
    brief.merge_range("B7:L9", short_note, note_fmt)
    brief.merge_range("B11:C11", "PHÂN NHÓM ĐỐI TƯỢNG", fmt_section)
    brief.write_row("B12", ["Nhóm", "Số lượt"], fmt_header)
    groups = recognition_breakdown(summary["class_counts"])
    for row, (label, val) in enumerate((("Người", groups["people"]), ("Phương tiện", groups["vehicles"]),
                                         ("Khác/chưa phân loại", groups["other"])), start=12):
        brief.write(row,1,label,fmt_text);brief.write_number(row,2,val,fmt_center)
    brief.merge_range("B18:C18", "LOẠI PHƯƠNG TIỆN", fmt_section)
    brief.write_row("B19", ["Loại", "Số lượt"], fmt_header)
    for row,(label,val) in enumerate(groups["vehicle_types"].most_common(),start=19):
        brief.write(row,1,label,fmt_text);brief.write_number(row,2,val,fmt_center)
    if groups["total"]:
        chart = wb.add_chart({"type":"column"})
        chart.add_series({"name":"Lượt ghi nhận", "categories":"='Tóm tắt nhận diện'!$B$13:$B$15",
                          "values":"='Tóm tắt nhận diện'!$C$13:$C$15", "fill":{"color":c["blue"]}})
        chart.set_title({"name":"Cơ cấu người và phương tiện"});chart.set_legend({"none":True})
        chart.set_y_axis({"name":"Lượt ghi nhận", "major_gridlines":{"visible":False}})
        chart.set_size({"width":560,"height":260});brief.insert_chart("E11",chart)
    if groups["vehicle_types"]:
        end_row=19+len(groups["vehicle_types"])
        chart2=wb.add_chart({"type":"bar"})
        chart2.add_series({"name":"Số lượt", "categories":f"='Tóm tắt nhận diện'!$B$20:$B${end_row}",
                           "values":f"='Tóm tắt nhận diện'!$C$20:$C${end_row}","fill":{"color":c["cyan"]}})
        chart2.set_title({"name":"Chi tiết loại phương tiện"});chart2.set_legend({"none":True})
        chart2.set_size({"width":560,"height":255});brief.insert_chart("E27",chart2)
    brief.merge_range("B40:L42", "ĐỊNH NGHĨA: Số liệu trên sheet này là tổng lượt ghi nhận trong bảng chi tiết "
                      "SQL Server. Không mặc nhiên là số cá thể duy nhất, số track duy nhất hay số lượt qua vạch. "
                      "Phân tích theo nguồn và thời gian xem các sheet Dashboard và thống kê liên quan.", note_fmt)
    brief.freeze_panes(5,1);brief.set_landscape();brief.fit_to_pages(1,1)

    # Báo cáo điều hành: câu chữ tiếng Việt + chỉ số truy vết, không diễn giải độ chính xác giả.
    exec_ws = wb.add_worksheet("Điều hành số")
    exec_ws.hide_gridlines(2)
    exec_ws.set_tab_color(c["cyan"])
    exec_ws.set_column("A:A", 3)
    exec_ws.set_column("B:B", 37)
    exec_ws.set_column("C:C", 24)
    exec_ws.set_column("D:J", 15)
    exec_ws.set_row(1, 35)
    exec_ws.merge_range("B2:J3", "BÁO CÁO ĐIỀU HÀNH SỐ | YOLO TRAFFIC", fmt_title)
    exec_ws.merge_range("B4:J4", f"Kỳ phân tích: {_range_label(start_dt, end_dt)} • Nguồn: các bản ghi hệ thống", fmt_sub)
    exec_ws.merge_range("B6:J6", "TÓM TẮT TỰ ĐỘNG BẰNG TIẾNG VIỆT", fmt_section)
    fmt_narrative = wb.add_format({"font_name":"Arial", "font_size":11, "font_color":c["ink"],
                                   "bg_color":"#EDF5FF", "text_wrap": True, "valign":"vcenter",
                                   "border":1, "border_color":c["border"]})
    r = 7
    for sentence in digital["paragraphs"]:
        exec_ws.merge_range(r, 1, r+1, 9, sentence, fmt_narrative)
        exec_ws.set_row(r, 25); exec_ws.set_row(r+1, 23)
        r += 3
    r += 1
    exec_ws.merge_range(r, 1, r, 9, "CHỈ SỐ QUẢN TRỊ & ĐỐI SOÁT DỮ LIỆU", fmt_section)
    r += 1
    exec_ws.write_row(r, 1, ["Chỉ số", "Giá trị"], fmt_header)
    for name, qty in digital["counters"].items():
        r += 1
        exec_ws.write(r, 1, name, fmt_text)
        exec_ws.write_number(r, 2, int(qty), fmt_center)
    r += 2
    exec_ws.merge_range(r, 1, r, 9, "PHẠM VI DIỄN GIẢI", fmt_section)
    r += 1
    exec_ws.merge_range(r, 1, r+2, 9, "Dữ liệu SQL Server chỉ hỗ trợ báo cáo số lượt bản ghi; "
                        "không suy diễn cá thể duy nhất, số lượt qua vạch hay tỷ lệ AI chính xác. "
                        "Kết quả cần được đối chiếu với thực tế và bộ kiểm thử gán nhãn.", fmt_narrative)
    exec_ws.freeze_panes(5, 1)
    exec_ws.set_landscape(); exec_ws.fit_to_pages(1, 1)
    exec_ws.set_paper(9)
    exec_ws.set_header("&CYOLO TRAFFIC MANAGER - NHÓM 2")
    exec_ws.set_footer("&L Dữ liệu số nội bộ &R Trang &P / &N")

    # Dashboard
    ws = wb.add_worksheet("Dashboard")
    ws.hide_gridlines(2)
    ws.set_tab_color(c["blue"])
    ws.set_column("A:A", 2.5)
    ws.set_column("B:M", 14)
    ws.set_column("B:B", 22)
    ws.set_row(0, 8)
    ws.merge_range("B2:M3", "YOLO TRAFFIC | NHÓM 2 — BÁO CÁO GIAO THÔNG", fmt_title)
    ws.merge_range("B4:M4", f"Khoảng dữ liệu: {_range_label(start_dt, end_dt)}  •  Xuất lúc: {datetime.now():%d/%m/%Y %H:%M:%S}", fmt_sub)

    trend_display = "—"
    trend_format = fmt_kpi
    if trend_pct is not None:
        trend_display = f"{'▲' if trend_pct >= 0 else '▼'} {abs(trend_pct):.1%}"
        trend_format = fmt_kpi_up if trend_pct >= 0 else fmt_kpi_down
    kpis = [
        ("B6:C6", "B7:C8", "PHIÊN NHẬN DIỆN", summary["session_count"], fmt_kpi),
        ("D6:E6", "D7:E8", "TỔNG ĐỐI TƯỢNG", summary["total_objects"], fmt_kpi),
        ("F6:G6", "F7:G8", "BIỂN SỐ", summary["plate_count"], fmt_kpi),
        ("H6:I6", "H7:I8", "SỰ KIỆN QUA VẠCH", summary["event_count"], fmt_kpi),
        ("J6:K6", "J7:K8", "CONFIDENCE TB", f"{summary['overall_avg_conf']:.1%}", fmt_kpi),
        ("L6:M6", "L7:M8", f"XU HƯỚNG • {trend_name.upper()}", trend_display, trend_format),
    ]
    for label_rng, val_rng, label, value, value_fmt in kpis:
        ws.merge_range(label_rng, label, fmt_kpi_label)
        ws.merge_range(val_rng, value, value_fmt)

    ws.merge_range("B10:E10", "THỐNG KÊ PHƯƠNG TIỆN", fmt_section)
    ws.write_row("B11", ["Loại phương tiện", "Số lượng", "Confidence TB"], fmt_header)
    row = 11
    class_rows: list[tuple[str, int, float]] = []
    for name, qty in summary["class_counts"].most_common():
        avg = float(summary["avg_by_class"].get(name, 0.0))
        class_rows.append((name, qty, avg))
        ws.write(row, 1, name, fmt_text)
        ws.write_number(row, 2, qty, fmt_center)
        ws.write_number(row, 3, avg, fmt_pct)
        row += 1
    if not class_rows:
        ws.write(row, 1, "Chưa có dữ liệu", fmt_text)
        ws.write_number(row, 2, 0, fmt_center)
        ws.write_number(row, 3, 0, fmt_pct)
        row += 1
    ws.conditional_format(11, 2, max(row - 1, 11), 2, {"type": "data_bar", "bar_color": c["blue"]})
    ws.conditional_format(11, 3, max(row - 1, 11), 3, {"type": "3_color_scale", "min_color": "#FEE2E2", "mid_color": "#FEF3C7", "max_color": "#DCFCE7"})

    bar = wb.add_chart({"type": "column"})
    if True:  # Luôn có 1 chuỗi; dòng 0 thay thế khi kỳ không có dữ liệu.
        bar.add_series({
            "name": "Số lượng",
            "categories": ["Dashboard", 11, 1, row - 1, 1],
            "values": ["Dashboard", 11, 2, row - 1, 2],
            "fill": {"color": c["blue"]}, "border": {"none": True},
            "data_labels": {"value": True},
        })
    bar.set_title({"name": "Số lượng phương tiện theo loại"})
    bar.set_legend({"none": True})
    bar.set_y_axis({"major_gridlines": {"visible": True, "line": {"color": "#E8EEF5"}}, "min": 0})
    bar.set_chartarea({"border": {"none": True}})
    bar.set_plotarea({"border": {"none": True}})
    ws.insert_chart("F10", bar, {"x_scale": 1.55, "y_scale": 1.10})

    ws.merge_range("B22:E22", "PHÂN TÍCH MÀU BIỂN", fmt_section)
    ws.write_row("B23", ["Màu biển", "Số lượng"], fmt_header)
    prow = 23
    for name, qty in summary["plate_colors"].most_common():
        ws.write(prow, 1, name, fmt_text)
        ws.write_number(prow, 2, qty, fmt_center)
        prow += 1
    if prow == 23:
        ws.write(prow, 1, "Chưa có dữ liệu", fmt_text)
        ws.write_number(prow, 2, 0, fmt_center)
        prow += 1

    pie = wb.add_chart({"type": "doughnut"})
    if True:  # Excel bắt buộc có ít nhất một series.
        pie.add_series({
            "name": "Màu biển",
            "categories": ["Dashboard", 23, 1, prow - 1, 1],
            "values": ["Dashboard", 23, 2, prow - 1, 2],
            "data_labels": {"percentage": True, "category": True, "leader_lines": True},
        })
    pie.set_title({"name": "Tỷ lệ màu biển số"})
    pie.set_hole_size(58)
    pie.set_legend({"position": "bottom"})
    pie.set_chartarea({"border": {"none": True}})
    ws.insert_chart("F22", pie, {"x_scale": 1.40, "y_scale": 1.10})

    ws.merge_range("B34:M34", f"XU HƯỚNG LƯU LƯỢNG • {granularity.upper()}", fmt_section)
    ws.write("B35", "Biểu đồ lấy trực tiếp từ dữ liệu SQL Server trong khoảng thời gian đã chọn.", fmt_note)

    # Trend sheet first so dashboard chart can reference it.
    tr = wb.add_worksheet("Xu hướng")
    tr.hide_gridlines(2)
    tr.set_tab_color(c["purple"])
    tr.write_row(0, 0, ["Thời điểm", "Tổng phương tiện", "Tăng/Giảm", "% thay đổi"], fmt_header)
    for idx, item in enumerate(trend, start=1):
        tr.write(idx, 0, item["label"], fmt_text)
        tr.write_number(idx, 1, int(item["total"]), fmt_center)
        if idx == 1:
            tr.write_number(idx, 2, 0, fmt_delta)
            tr.write_blank(idx, 3, None, fmt_pct)
        else:
            excel_row = idx + 1
            tr.write_formula(idx, 2, f"=B{excel_row}-B{excel_row-1}", fmt_delta)
            tr.write_formula(idx, 3, f'=IF(B{excel_row-1}=0,"",C{excel_row}/B{excel_row-1})', fmt_pct)
    trend_end = max(1, len(trend))
    tr.set_column("A:A", 20); tr.set_column("B:D", 18)
    tr.freeze_panes(1, 0)
    tr.conditional_format(1, 2, trend_end, 2, {"type": "3_color_scale", "min_color": "#FECACA", "mid_color": "#FFFFFF", "max_color": "#BBF7D0"})
    tr.conditional_format(1, 3, trend_end, 3, {"type": "3_color_scale", "min_color": "#FECACA", "mid_color": "#FFFFFF", "max_color": "#BBF7D0"})
    tr.add_table(0, 0, trend_end, 3, {"style": "Table Style Medium 4", "columns": [{"header": h} for h in ["Thời điểm", "Tổng phương tiện", "Tăng/Giảm", "% thay đổi"]]})

    line = wb.add_chart({"type": "line"})
    if not trend:
        tr.write(1, 0, "Chưa có dữ liệu", fmt_text)
        tr.write_number(1, 1, 0, fmt_center)
    if True:
        line.add_series({
            "name": "Tổng phương tiện",
            "categories": ["Xu hướng", 1, 0, max(1, len(trend)), 0],
            "values": ["Xu hướng", 1, 1, max(1, len(trend)), 1],
            "line": {"color": c["cyan"], "width": 2.5},
            "marker": {"type": "circle", "size": 5, "border": {"color": c["blue"]}, "fill": {"color": c["white"]}},
            "data_labels": {"value": True},
        })
    line.set_title({"name": "Xu hướng tăng / giảm lưu lượng"})
    line.set_legend({"none": True})
    line.set_y_axis({"min": 0, "major_gridlines": {"visible": True, "line": {"color": "#E8EEF5"}}})
    line.set_chartarea({"border": {"none": True}})
    line.set_plotarea({"border": {"none": True}})
    ws.insert_chart("B36", line, {"x_scale": 2.35, "y_scale": 1.25})
    ws.write("B54", "Nhóm 2 | Dữ liệu thực từ SQL Server • Chỉ số confidence không phải độ chính xác kiểm thử.", fmt_note)
    ws.freeze_panes(5, 1)

    # Sessions
    sess = wb.add_worksheet("Phiên nhận diện")
    sess.hide_gridlines(2); sess.set_tab_color(c["cyan"])
    headers = ["ID", "Nguồn", "Loại", "Tổng đối tượng", "Thời gian", "Đường dẫn kết quả"]
    sess.write_row(0, 0, headers, fmt_header)
    for r, item in enumerate(bundle.get("sessions", []), start=1):
        sess.write_number(r, 0, int(item.get("id", 0)), fmt_center)
        sess.write(r, 1, str(item.get("source_name", "")), fmt_text)
        sess.write(r, 2, str(item.get("source_type", "")), fmt_center)
        sess.write_number(r, 3, int(item.get("total_objects", 0) or 0), fmt_center)
        created = item.get("created_at")
        if isinstance(created, datetime): sess.write_datetime(r, 4, created, fmt_date)
        else: sess.write(r, 4, _safe_text(created), fmt_center)
        sess.write(r, 5, str(item.get("output_path", "") or ""), fmt_text)
    endr = max(1, len(bundle.get("sessions", [])))
    sess.add_table(0, 0, endr, len(headers)-1, {"style": "Table Style Medium 2", "columns": [{"header": h} for h in headers]})
    sess.set_column("A:A", 8); sess.set_column("B:B", 34); sess.set_column("C:C", 12); sess.set_column("D:D", 16); sess.set_column("E:E", 21); sess.set_column("F:F", 52)
    sess.freeze_panes(1, 0)

    # Vehicle details
    det = wb.add_worksheet("Phương tiện")
    det.hide_gridlines(2); det.set_tab_color(c["green"])
    headers = ["ID phiên", "Nguồn", "Loại phương tiện", "Số lượng", "Confidence TB", "Thời gian"]
    det.write_row(0, 0, headers, fmt_header)
    for r, item in enumerate(bundle.get("details", []), start=1):
        det.write_number(r, 0, int(item.get("detection_id", 0)), fmt_center)
        det.write(r, 1, str(item.get("source_name", "")), fmt_text)
        det.write(r, 2, str(item.get("class_name", "")), fmt_text)
        det.write_number(r, 3, int(item.get("quantity", 0) or 0), fmt_center)
        det.write_number(r, 4, float(item.get("avg_confidence", 0.0) or 0.0), fmt_pct)
        created = item.get("created_at")
        if isinstance(created, datetime): det.write_datetime(r, 5, created, fmt_date)
        else: det.write(r, 5, _safe_text(created), fmt_center)
    det_end = max(1, len(bundle.get("details", [])))
    det.add_table(0, 0, det_end, len(headers)-1, {"style": "Table Style Medium 4", "columns": [{"header": h} for h in headers]})
    det.set_column("A:A", 10); det.set_column("B:B", 32); det.set_column("C:C", 20); det.set_column("D:E", 16); det.set_column("F:F", 21)
    det.conditional_format(1, 4, det_end, 4, {"type": "3_color_scale", "min_color": "#FEE2E2", "mid_color": "#FEF3C7", "max_color": "#DCFCE7"})
    det.freeze_panes(1, 0)

    # Plates
    pls = wb.add_worksheet("Biển số")
    pls.hide_gridlines(2); pls.set_tab_color(c["yellow"])
    headers = ["ID phiên", "Nguồn", "Track ID", "Loại xe", "Biển số", "Màu biển", "Nhóm biển", "Conf phát hiện", "Conf OCR", "Thời gian"]
    pls.write_row(0, 0, headers, fmt_header)
    plate_fmt = wb.add_format({"bold": True, "font_color": c["blue"], "bg_color": "#FFFFFF", "border": 1, "border_color": c["border"], "align": "center"})
    for r, item in enumerate(bundle.get("plates", []), start=1):
        pls.write_number(r, 0, int(item.get("detection_id", 0)), fmt_center)
        pls.write(r, 1, str(item.get("source_name", "")), fmt_text)
        if item.get("track_id") is None: pls.write_blank(r, 2, None, fmt_center)
        else: pls.write_number(r, 2, int(item.get("track_id")), fmt_center)
        pls.write(r, 3, str(item.get("vehicle_type", "")), fmt_text)
        pls.write(r, 4, str(item.get("plate_text", "")), plate_fmt)
        pls.write(r, 5, str(item.get("plate_color", "")), fmt_center)
        pls.write(r, 6, str(item.get("plate_category", "")), fmt_text)
        pls.write_number(r, 7, float(item.get("plate_confidence", 0.0) or 0.0), fmt_pct)
        pls.write_number(r, 8, float(item.get("ocr_confidence", 0.0) or 0.0), fmt_pct)
        created = item.get("created_at")
        if isinstance(created, datetime): pls.write_datetime(r, 9, created, fmt_date)
        else: pls.write(r, 9, _safe_text(created), fmt_center)
    pls_end = max(1, len(bundle.get("plates", [])))
    pls.add_table(0, 0, pls_end, len(headers)-1, {"style": "Table Style Medium 9", "columns": [{"header": h} for h in headers]})
    pls.set_column("A:A", 10); pls.set_column("B:B", 30); pls.set_column("C:C", 10); pls.set_column("D:D", 15); pls.set_column("E:E", 18); pls.set_column("F:F", 13); pls.set_column("G:G", 42); pls.set_column("H:I", 15); pls.set_column("J:J", 21)
    pls.conditional_format(1, 7, pls_end, 8, {"type": "3_color_scale", "min_color": "#FEE2E2", "mid_color": "#FEF3C7", "max_color": "#DCFCE7"})
    pls.freeze_panes(1, 0)

    # Events
    evt = wb.add_worksheet("Sự kiện")
    evt.hide_gridlines(2); evt.set_tab_color(c["purple"])
    headers = ["ID phiên", "Nguồn", "Track ID", "Loại phương tiện", "Hướng", "Frame", "Confidence", "Thời gian"]
    evt.write_row(0, 0, headers, fmt_header)
    for r, item in enumerate(bundle.get("events", []), start=1):
        evt.write_number(r, 0, int(item.get("detection_id", 0)), fmt_center)
        evt.write(r, 1, str(item.get("source_name", "")), fmt_text)
        if item.get("track_id") is None: evt.write_blank(r, 2, None, fmt_center)
        else: evt.write_number(r, 2, int(item.get("track_id")), fmt_center)
        evt.write(r, 3, str(item.get("class_name", "")), fmt_text)
        evt.write(r, 4, str(item.get("direction", "")), fmt_center)
        if item.get("frame_index") is None: evt.write_blank(r, 5, None, fmt_center)
        else: evt.write_number(r, 5, int(item.get("frame_index")), fmt_center)
        evt.write_number(r, 6, float(item.get("confidence", 0.0) or 0.0), fmt_pct)
        created = item.get("created_at")
        if isinstance(created, datetime): evt.write_datetime(r, 7, created, fmt_date)
        else: evt.write(r, 7, _safe_text(created), fmt_center)
    evt_end = max(1, len(bundle.get("events", [])))
    evt.add_table(0, 0, evt_end, len(headers)-1, {"style": "Table Style Medium 5", "columns": [{"header": h} for h in headers]})
    evt.set_column("A:A", 10); evt.set_column("B:B", 30); evt.set_column("C:C", 10); evt.set_column("D:D", 20); evt.set_column("E:E", 12); evt.set_column("F:F", 12); evt.set_column("G:G", 14); evt.set_column("H:H", 21)
    evt.freeze_panes(1, 0)

    # Phân tích nâng cao: các chuỗi lấy từ chính bundle SQL Server.
    ana = wb.add_worksheet("Phân tích nâng cao")
    ana.hide_gridlines(2)
    ana.set_tab_color(c["blue"])
    ana.set_column("A:A", 2.5)
    ana.set_column("B:B", 27)
    ana.set_column("C:C", 19)
    ana.set_column("D:D", 3)
    ana.set_column("E:E", 27)
    ana.set_column("F:F", 19)
    ana.set_column("G:N", 13)
    ana.merge_range("B2:N3", "PHÂN TÍCH CHI TIẾT • GIAO THÔNG & ANPR", fmt_title)
    ana.merge_range("B4:N4", f"Kỳ thống kê: {_range_label(start_dt, end_dt)} | Nguồn: SQL Server | Không tạo dữ liệu giả", fmt_sub)

    src_counts = Counter(str(x.get("source_type") or "Không rõ") for x in bundle.get("sessions", []))
    categories = summary["plate_categories"]
    directions = summary["directions"]
    conf_rows = [(name, summary["avg_by_class"].get(name, 0)) for name, _ in summary["class_counts"].most_common()]

    def chart_block(title, data, start_col, start_row, anchor_cell, kind="column", percentage=False):
        ana.write(start_row, start_col, title, fmt_section)
        ana.write_row(start_row + 1, start_col, ["Nhóm", "Giá trị"], fmt_header)
        vals = list(data) if data else [("Chưa có dữ liệu", 0)]
        for i, (label, num) in enumerate(vals):
            ana.write(start_row + 2 + i, start_col, str(label), fmt_text)
            ana.write_number(start_row + 2 + i, start_col + 1, float(num), fmt_pct if percentage else fmt_center)
        chart = wb.add_chart({"type": kind})
        chart.add_series({
            "name": title,
            "categories": ["Phân tích nâng cao", start_row + 2, start_col, start_row + 1 + len(vals), start_col],
            "values": ["Phân tích nâng cao", start_row + 2, start_col + 1, start_row + 1 + len(vals), start_col + 1],
            "fill": {"color": c["blue"]},
            "data_labels": {"value": True},
        })
        chart.set_title({"name": title, "name_font": {"name": "Arial", "size": 12, "bold": True, "color": "#15324E"}})
        chart.set_legend({"none": True})
        chart.set_style(10)
        chart.set_size({"width": 560, "height": 300})
        chart.set_x_axis({"name_font": {"color": "#334155"}, "num_font": {"color": "#334155", "size": 9}})
        chart.set_y_axis({"min": 0, "major_gridlines": {"visible": True, "line": {"color": "#E4EDF7"}}, "num_font": {"color": "#334155", "size": 9}})
        chart.set_y_axis({"min": 0, "num_format": "0%" if percentage else "0"})
        chart.set_chartarea({"border": {"none": True}})
        chart.set_plotarea({"border": {"none": True}})
        ana.insert_chart(anchor_cell, chart, {"x_scale": 1.08, "y_scale": 1.08})

    chart_block("Phiên theo nguồn dữ liệu", src_counts.most_common(), 1, 6, "H7")
    chart_block("Phân loại màu / nhóm biển", categories.most_common(), 4, 6, "H24")
    chart_block("Sự kiện theo hướng", directions.most_common(), 1, 37, "H42")
    chart_block("Confidence trung bình theo loại", conf_rows, 4, 37, "H59", percentage=True)
    # Hai góc nhìn bổ sung; số liệu được tổng hợp từ bản ghi nguồn SQL Server.
    popular_sources = Counter(str(x.get("source_name") or "Không xác định") for x in bundle.get("sessions", []))
    hours = Counter()
    for session in bundle.get("sessions", []):
        created = session.get("created_at")
        if isinstance(created, datetime):
            hours[f"{created.hour:02d}h"] += int(session.get("total_objects", 0) or 0)
    chart_block("Nguồn nhận diện thường gặp (Top 10)", popular_sources.most_common(10), 1, 77, "H79")
    chart_block("Lưu lượng theo giờ trong ngày", sorted(hours.items()), 4, 97, "H99")
    ana.write("B137", "Confidence là điểm mô hình, không phải Accuracy/mAP đo trên dữ liệu đã gán nhãn.", fmt_note)
    ana.freeze_panes(5, 1)

    # Tài liệu hướng dẫn đọc báo cáo; phân biệt số lượt nhận diện và số xe duy nhất.
    guide = wb.add_worksheet("Hướng dẫn đọc")
    guide.set_tab_color(c["green"])
    guide.set_column("A:A", 28)
    guide.set_column("B:B", 92)
    guide.write_row("A1", ["Chỉ số / Sheet", "Ý nghĩa và lưu ý"], fmt_header)
    descriptions = [
        ("Dashboard", "KPI tổng hợp và biểu đồ trực quan trong khoảng ngày đã lọc."),
        ("Phân tích nâng cao", "Cơ cấu nguồn ảnh/video/camera, nhóm biển, hướng đi và confidence."),
        ("Xu hướng", "Tổng đối tượng theo giờ/ngày/tháng dựa trên dữ liệu phiên nhận diện."),
        ("Phiên nhận diện", "Mỗi dòng tương ứng một lần xử lý nguồn; có thể chứa nhiều đối tượng."),
        ("Phương tiện", "Số lượng dự đoán theo nhãn, không mặc nhiên là số xe duy nhất ngoài thực tế."),
        ("Biển số", "Kết quả OCR đã lưu, độ tin cậy không đồng nghĩa tỷ lệ đọc đúng."),
        ("Sự kiện", "Bản ghi qua vạch/hướng có lưu trong SQL Server."),
        ("Thiếu dữ liệu", "Biểu đồ dùng mục 'Chưa có dữ liệu' = 0 để mở được file Excel; không phải dữ liệu mô phỏng."),
        ("Nguồn dữ liệu", "Truy vấn SQL Server, chỉ lấy các bản ghi trong khoảng ngày người dùng chọn."),
    ]
    for i, pair in enumerate(descriptions, 1):
        guide.write_row(i, 0, pair, fmt_text)
    guide.freeze_panes(1, 0)

    wb.close()
    return str(path)


def _pdf_chart_bar(summary: dict[str, Any], regular: str):
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.lib import colors

    items = summary["class_counts"].most_common(6)
    if not items:
        return None
    drawing = Drawing(330, 190)
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 42, 35, 265, 125
    chart.data = [[qty for _, qty in items]]
    chart.categoryAxis.categoryNames = [name for name, _ in items]
    chart.categoryAxis.labels.fontName = regular
    chart.categoryAxis.labels.fontSize = 9
    chart.categoryAxis.labels.angle = 12
    chart.valueAxis.labels.fontName = regular
    chart.valueAxis.labels.fontSize = 9
    chart.valueAxis.valueMin = 0
    chart.bars[0].fillColor = colors.HexColor("#2E7CF6")
    chart.bars[0].strokeColor = None
    drawing.add(chart)
    return drawing


def _pdf_chart_pie(summary: dict[str, Any], regular: str):
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.piecharts import Pie
    from reportlab.lib import colors

    items = summary["plate_colors"].most_common(6)
    if not items:
        return None
    drawing = Drawing(330, 190)
    pie = Pie()
    pie.x, pie.y, pie.width, pie.height = 88, 23, 145, 145
    pie.data = [qty for _, qty in items]
    pie.labels = [f"{name} ({qty})" for name, qty in items]
    pie.slices.fontName = regular
    pie.slices.fontSize = 8.5
    palette = ["#2E7CF6", "#20D67A", "#FFC436", "#7A45FF", "#22B7FF", "#FF5964"]
    for idx, value in enumerate(palette[:len(items)]):
        pie.slices[idx].fillColor = colors.HexColor(value)
    drawing.add(pie)
    return drawing


def _pdf_chart_line(trend: list[dict[str, Any]], regular: str):
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.graphics.charts.linecharts import HorizontalLineChart
    from reportlab.lib import colors

    if not trend:
        return None
    drawing = Drawing(690, 210)
    chart = HorizontalLineChart()
    chart.x, chart.y, chart.width, chart.height = 48, 42, 615, 125
    chart.data = [[int(x["total"]) for x in trend]]
    chart.categoryAxis.categoryNames = [x["label"] for x in trend]
    chart.categoryAxis.labels.fontName = regular
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 20 if len(trend) > 8 else 0
    chart.valueAxis.labels.fontName = regular
    chart.valueAxis.labels.fontSize = 9
    chart.valueAxis.valueMin = 0
    chart.lines[0].strokeColor = colors.HexColor("#22B7FF")
    chart.lines[0].strokeWidth = 2.2
    chart.joinedLines = 1
    drawing.add(chart)
    drawing.add(String(48, 185, "Xu hướng lưu lượng trong khoảng báo cáo", fontName=regular, fontSize=10, fillColor=colors.HexColor("#172033")))
    return drawing


def export_report_pdf(
    bundle: dict[str, list[dict[str, Any]]], start_dt: datetime, end_dt: datetime
) -> str:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"BaoCao_Nhom2_PRO_{start_dt:%Y%m%d}_{(end_dt-timedelta(days=1)):%Y%m%d}_{stamp}.pdf"
    summary = _build_summary(bundle)
    trend, granularity = _build_trend(bundle, start_dt, end_dt)
    trend_name, trend_pct = _trend_status(trend)
    digital = _digital_insights(bundle, summary, trend, start_dt, end_dt)

    regular, bold = "Helvetica", "Helvetica-Bold"
    font_candidates = [
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
    ]
    for reg_path, bold_path in font_candidates:
        if reg_path.exists() and bold_path.exists():
            pdfmetrics.registerFont(TTFont("ReportRegular", str(reg_path)))
            pdfmetrics.registerFont(TTFont("ReportBold", str(bold_path)))
            regular, bold = "ReportRegular", "ReportBold"
            break

    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), rightMargin=11*mm, leftMargin=11*mm, topMargin=10*mm, bottomMargin=10*mm)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("TitleVN", parent=styles["Title"], fontName=bold, fontSize=20, textColor=colors.HexColor("#07111F"), alignment=TA_CENTER, spaceAfter=5)
    h2 = ParagraphStyle("H2VN", parent=styles["Heading2"], fontName=bold, fontSize=12, textColor=colors.HexColor("#2E7CF6"), spaceBefore=7, spaceAfter=5)
    body = ParagraphStyle("BodyVN", parent=styles["BodyText"], fontName=regular, fontSize=8.5, leading=11)

    trend_text = "—" if trend_pct is None else f"{'Tăng' if trend_pct >= 0 else 'Giảm'} {abs(trend_pct):.1%}"
    story = [
        Paragraph("YOLO TRAFFIC MANAGER | NHÓM 2 — BÁO CÁO PHÂN TÍCH GIAO THÔNG", title),
        Paragraph(f"Khoảng dữ liệu: {_range_label(start_dt, end_dt)} • Xuất lúc {datetime.now():%d/%m/%Y %H:%M:%S}", body),
        Spacer(1, 3*mm),
    ]
    kpi = [
        ["Phiên nhận diện", "Tổng đối tượng", "Biển số", "Sự kiện", "Confidence TB", f"Xu hướng ({granularity.lower()})"],
        [str(summary["session_count"]), str(summary["total_objects"]), str(summary["plate_count"]), str(summary["event_count"]), f"{summary['overall_avg_conf']:.1%}", trend_text],
    ]
    kt = Table(kpi, colWidths=[39*mm]*6, rowHeights=[8*mm, 12*mm])
    kt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#11233A")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("BACKGROUND", (0,1), (-1,1), colors.HexColor("#F5F8FC")), ("TEXTCOLOR", (0,1), (-1,1), colors.HexColor("#172033")),
        ("FONTNAME", (0,0), (-1,0), bold), ("FONTNAME", (0,1), (-1,1), bold),
        ("FONTSIZE", (0,0), (-1,0), 7.5), ("FONTSIZE", (0,1), (-1,1), 12),
        ("ALIGN", (0,0), (-1,-1), "CENTER"), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D8E3F0")),
    ]))
    story.extend([kt, Spacer(1, 4*mm)])

    # Diễn giải tự động: chỉ dùng số liệu thực trong SQL, không gán nhầm confidence = accuracy.
    from xml.sax.saxutils import escape as xml_escape
    insights = ["TÓM TẮT ĐIỀU HÀNH · DIỄN GIẢI TỰ ĐỘNG"] + digital["paragraphs"]
    insight_cells = [[Paragraph(xml_escape(insights[0]), ParagraphStyle("InsightHead", parent=body, fontName=bold, fontSize=10, textColor=colors.HexColor("#144E8B")))]]
    for paragraph in insights[1:]:
        insight_cells.append([Paragraph(xml_escape(paragraph), body)])
    insight_panel = Table(insight_cells, colWidths=[234*mm])
    insight_panel.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#ECF5FF")),
        ("BOX", (0,0),(-1,-1), .7, colors.HexColor("#A8D2F5")),
        ("LEFTPADDING", (0,0),(-1,-1), 10),
        ("RIGHTPADDING", (0,0),(-1,-1), 10),
        ("TOPPADDING", (0,0),(-1,-1), 4),
        ("BOTTOMPADDING", (0,0),(-1,-1), 4),
    ]))
    story.extend([insight_panel, Spacer(1, 4*mm)])

    story.append(Paragraph("Phân loại người, phương tiện và đối soát dữ liệu", h2))
    quality_rows = [["Chỉ số", "Giá trị"]] + [[k, str(v)] for k, v in digital["counters"].items()]
    quality_table = Table(quality_rows, colWidths=[140*mm, 46*mm], repeatRows=1, hAlign="LEFT")
    quality_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#11233A")),
        ("TEXTCOLOR", (0,0),(-1,0), colors.white),
        ("FONTNAME", (0,0),(-1,0),bold), ("FONTNAME", (0,1),(-1,-1),regular),
        ("GRID",(0,0),(-1,-1),.3, colors.HexColor("#D8E3F0")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F5F8FC")]),
        ("FONTSIZE",(0,0),(-1,-1),8),
    ]))
    story.extend([quality_table, Spacer(1,4*mm)])

    bar = _pdf_chart_bar(summary, regular)
    pie = _pdf_chart_pie(summary, regular)
    if bar or pie:
        chart_cells = [bar or Paragraph("Chưa có dữ liệu phương tiện", body), pie or Paragraph("Chưa có dữ liệu màu biển", body)]
        chart_table = Table([chart_cells], colWidths=[118*mm, 118*mm])
        chart_table.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP")]))
        story.append(chart_table)

    line = _pdf_chart_line(trend, regular)
    if line:
        story.extend([Spacer(1, 2*mm), line])

    # Biểu đồ bổ sung từ dữ liệu thật: cơ cấu nguồn và độ tin cậy theo loại.
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.graphics.charts.barcharts import HorizontalBarChart
    from reportlab.graphics.charts.piecharts import Pie
    src_counts = Counter(str(x.get("source_type") or "Không xác định") for x in bundle.get("sessions", []))
    if src_counts or summary["avg_by_class"]:
        story.extend([PageBreak(), Paragraph("PHÂN TÍCH CHUYÊN SÂU • DỮ LIỆU GỐC SQL SERVER", h2)])
        if src_counts:
            source_chart = Drawing(330, 190)
            pc = Pie()
            pc.x, pc.y, pc.width, pc.height = 70, 20, 140, 140
            si = src_counts.most_common(6)
            pc.data = [v for _, v in si]
            pc.labels = [f"{n}: {v}" for n, v in si]
            pc.slices.fontName = regular
            pc.slices.fontSize = 9
            palette = ["#2E7CF6", "#20D67A", "#FFC436", "#7A45FF", "#22B7FF", "#FF5964"]
            for j in range(len(si)):
                pc.slices[j].fillColor = colors.HexColor(palette[j])
            source_chart.add(pc)
            story.extend([Paragraph("Cơ cấu phiên nhận diện theo nguồn đầu vào", h2), source_chart])
        confidence_items = sorted(summary["avg_by_class"].items(), key=lambda kv: kv[1], reverse=True)[:6]
        if confidence_items:
            confidence_chart = Drawing(680, 210)
            cb = HorizontalBarChart()
            cb.x, cb.y, cb.width, cb.height = 130, 35, 475, 140
            cb.data = [[round(float(v)*100, 1) for _, v in confidence_items]]
            cb.categoryAxis.categoryNames = [n for n, _ in confidence_items]
            cb.categoryAxis.labels.fontName = regular
            cb.categoryAxis.labels.fontSize = 9
            cb.valueAxis.valueMin = 0
            cb.valueAxis.valueMax = 100
            cb.valueAxis.labels.fontName = regular
            cb.valueAxis.labels.fontSize = 9
            cb.bars[0].fillColor = colors.HexColor("#2E7CF6")
            cb.bars[0].strokeColor = None
            confidence_chart.add(cb)
            story.extend([Paragraph("Điểm tin cậy trung bình theo loại phương tiện (%)", h2), confidence_chart,
                          Paragraph("Lưu ý: Confidence là điểm dự đoán, không phải Accuracy hay mAP đo trên dữ liệu gán nhãn.", body)])
    # Dashboard trang tiếp theo: tập trung vào mẫu thời gian, các nguồn dữ liệu
    # và những nhóm biển; không tự bịa giá trị nếu tập SQL trống.
    top_sources = Counter(str(x.get("source_name") or "Không xác định") for x in bundle.get("sessions", []))
    hour_counts = Counter()
    for rec in bundle.get("sessions", []):
        dt = rec.get("created_at")
        if isinstance(dt, datetime):
            hour_counts[dt.hour] += int(rec.get("total_objects", 0) or 0)
    if top_sources or hour_counts or summary["plate_categories"]:
        story.extend([PageBreak(), Paragraph("TỔNG QUAN NGUỒN DỮ LIỆU VÀ PHÂN BỐ LƯU LƯỢNG", h2)])
        from reportlab.graphics.charts.barcharts import VerticalBarChart
        from reportlab.graphics.shapes import Drawing
        def horizontal_chart(title_text, values, width=630):
            story.append(Paragraph(title_text, h2))
            if not values or not any(float(v) > 0 for _, v in values):
                story.append(Paragraph("Không có dữ liệu tương ứng trong khoảng ngày được chọn.", body))
                return
            values = list(values)[:9]
            d = Drawing(width, 185)
            bar = HorizontalBarChart()
            bar.x, bar.y, bar.width, bar.height = 175, 28, width-200, 130
            bar.data = [[float(v) for _, v in values]]
            bar.categoryAxis.categoryNames = [str(n)[:28] for n, _ in values]
            bar.categoryAxis.labels.fontName = regular
            bar.categoryAxis.labels.fontSize = 8
            bar.valueAxis.labels.fontName = regular
            bar.valueAxis.labels.fontSize = 8
            bar.valueAxis.valueMin = 0
            bar.bars[0].fillColor = colors.HexColor("#2075CF")
            bar.bars[0].strokeColor = None
            d.add(bar)
            story.append(d)
        horizontal_chart("Nguồn có số phiên nhận diện nhiều nhất", top_sources.most_common(8))
        horizontal_chart("Lưu lượng theo giờ trong ngày", [(f"{h:02d} giờ", hour_counts[h]) for h in sorted(hour_counts)])
        horizontal_chart("Cơ cấu nhóm biển số", summary["plate_categories"].most_common(8))
    story.extend([PageBreak(), Paragraph("Thống kê phương tiện chi tiết", h2)])
    data = [["Loại phương tiện", "Số lượng", "Confidence TB"]]
    for name, qty in summary["class_counts"].most_common():
        data.append([name, qty, f"{summary['avg_by_class'].get(name,0):.1%}"])
    if len(data) == 1:
        data.append(["Chưa có dữ liệu", 0, "-"])
    t = Table(data, colWidths=[90*mm, 45*mm, 45*mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#2E7CF6")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), bold), ("FONTNAME", (0,1), (-1,-1), regular),
        ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#D8E3F0")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F8FC")]),
        ("ALIGN", (1,1), (-1,-1), "CENTER"), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(t)

    if trend:
        story.extend([Spacer(1, 5*mm), Paragraph("Bảng xu hướng tăng / giảm", h2)])
        tdat = [["Thời điểm", "Tổng", "Tăng/Giảm", "% thay đổi"]]
        for x in trend:
            pct = x["delta_pct"]
            tdat.append([x["label"], x["total"], f"{x['delta']:+d}", "—" if pct is None else f"{float(pct):+.1%}"])
        tt = Table(tdat, colWidths=[55*mm, 35*mm, 35*mm, 40*mm], repeatRows=1)
        tt.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#11233A")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,0), bold), ("FONTNAME", (0,1), (-1,-1), regular),
            ("GRID", (0,0), (-1,-1), 0.3, colors.HexColor("#D8E3F0")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFD")]),
            ("ALIGN", (1,1), (-1,-1), "CENTER"),
        ]))
        story.append(tt)

    plates = bundle.get("plates", [])
    if plates:
        story.extend([PageBreak(), Paragraph("Chi tiết biển số nhận diện", h2)])
        pdat = [["Phiên", "Nguồn", "Track", "Loại xe", "Biển số", "Màu", "Nhóm biển", "OCR", "Thời gian"]]
        for x in plates:
            pdat.append([
                x.get("detection_id", ""), str(x.get("source_name", ""))[:28], x.get("track_id", ""),
                x.get("vehicle_type", ""), x.get("plate_text", ""), x.get("plate_color", ""),
                str(x.get("plate_category", ""))[:38], f"{float(x.get('ocr_confidence',0) or 0):.1%}", _safe_text(x.get("created_at")),
            ])
        pt = Table(pdat, colWidths=[13*mm, 45*mm, 13*mm, 23*mm, 25*mm, 17*mm, 65*mm, 16*mm, 31*mm], repeatRows=1)
        pt.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#11233A")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,0), bold), ("FONTNAME", (0,1), (-1,-1), regular), ("FONTSIZE", (0,0), (-1,-1), 7.2),
            ("GRID", (0,0), (-1,-1), 0.3, colors.HexColor("#D8E3F0")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F8FC")]),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ]))
        story.append(pt)

    # Phụ lục chi tiết giúp PDF không chỉ có biểu đồ/KPI mà còn có dữ liệu truy vết.
    def append_detail_table(heading, headers, rows, widths):
        if not rows:
            return
        story.extend([PageBreak(), Paragraph(heading, h2)])
        matrix = [headers] + rows
        table = Table(matrix, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#11233A")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTNAME", (0,0), (-1,0), bold),
            ("FONTNAME", (0,1), (-1,-1), regular),
            ("FONTSIZE", (0,0), (-1,-1), 7),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F8FC")]),
            ("LINEBELOW", (0,0), (-1,-1), .2, colors.HexColor("#D8E3F0")),
        ]))
        story.append(table)

    append_detail_table("Danh sách phiên nhận diện", ["ID", "Tên nguồn", "Loại", "Số đối tượng", "Thời gian"], [
        [str(x.get("id","")), str(x.get("source_name", ""))[:75], str(x.get("source_type","")), str(x.get("total_objects", 0)), _safe_text(x.get("created_at"))]
        for x in bundle.get("sessions", [])
    ], [17*mm, 120*mm, 30*mm, 30*mm, 50*mm])
    append_detail_table("Chi tiết phân loại phương tiện", ["Phiên", "Nguồn", "Loại phương tiện", "Số lượng", "Confidence TB", "Thời gian"], [
        [str(x.get("detection_id","")), str(x.get("source_name",""))[:57], str(x.get("class_name","")), str(x.get("quantity",0)), f"{float(x.get('avg_confidence',0) or 0):.1%}", _safe_text(x.get("created_at"))]
        for x in bundle.get("details", [])
    ], [16*mm, 90*mm, 45*mm, 25*mm, 32*mm, 42*mm])
    append_detail_table("Chi tiết sự kiện qua vạch", ["Phiên", "Nguồn", "Loại", "Hướng", "Frame", "Confidence", "Thời gian"], [
        [str(x.get("detection_id","")), str(x.get("source_name",""))[:40], str(x.get("class_name","")), str(x.get("direction","")), str(x.get("frame_index","")), f"{float(x.get('confidence',0) or 0):.1%}", _safe_text(x.get("created_at"))]
        for x in bundle.get("events", [])
    ], [15*mm, 72*mm, 42*mm, 27*mm, 20*mm, 30*mm, 42*mm])
    def decorate_page(canvas, pdf_document):
        canvas.saveState()
        w, h = landscape(A4)
        canvas.setStrokeColor(colors.HexColor("#DAE5F2"))
        canvas.line(11*mm, 13*mm, w-11*mm, 13*mm)
        canvas.setFont(regular, 8)
        canvas.setFillColor(colors.HexColor("#60758E"))
        canvas.drawString(11*mm, 8*mm, "YOLO TRAFFIC | NHÓM 2 · XỬ LÝ ẢNH")
        canvas.drawRightString(w-11*mm, 8*mm, f"Trang {pdf_document.page}")
        canvas.restoreState()
    doc.build(story, onFirstPage=decorate_page, onLaterPages=decorate_page)
    return str(path)
