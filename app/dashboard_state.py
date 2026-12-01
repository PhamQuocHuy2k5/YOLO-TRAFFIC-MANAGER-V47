"""Pure helpers used by the desktop dashboard; no inference or SQL side effects."""
VEHICLES = ("Ô tô", "Xe máy", "Xe tải", "Xe buýt", "Xe đạp")


def session_totals(counts):
    return sum(int(counts.get(name, 0)) for name in VEHICLES), int(counts.get("Người", 0))


def crossing_count(analytics):
    # total_counted is the number of tracked objects, not crossing events.
    if analytics.get("crossing_events_count") is not None:
        return int(analytics["crossing_events_count"])
    return sum(int(v) for v in (analytics.get("direction_counts") or {}).values())


def _clock(seconds):
    seconds = max(0, int(seconds or 0))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def video_status(analytics, source):
    if source == "image":
        return "Ảnh • Kết quả xử lý"
    fps = float(analytics.get("fps", analytics.get("inference_fps", 0)) or 0)
    if source == "camera":
        return f"Camera • FPS: {fps:.1f}"
    elapsed = analytics.get("video_time_seconds", analytics.get("processed_seconds"))
    duration = analytics.get("duration_seconds")
    if elapsed is None or duration is None:
        return f"Video • FPS: {fps:.1f}"
    return f"{_clock(elapsed)} / {_clock(duration)} • FPS: {fps:.1f}"


def preview_size(image_size, widget_size, scaling=1.0):
    """Return logical CTkImage dimensions that fit the actual widget at current DPI."""
    iw, ih = image_size
    ww, wh = widget_size
    if min(iw, ih) <= 0 or min(ww, wh) <= 12 or scaling <= 0:
        return None
    ratio = min((ww - 8) / scaling / iw, (wh - 8) / scaling / ih)
    return max(1, int(iw * ratio)), max(1, int(ih * ratio))


def plate_rows(records):
    out = []
    for item in records or []:
        conf = item.get("ocr_confidence")
        try:
            conf = float(conf)
            score = f"{conf:.0%}" if 0 <= conf <= 1 else "—"
        except (ValueError, TypeError):
            score = "—"
        track = item.get("track_id")
        out.append((str(item.get("plate_text") or "Không đọc được"),
                    str(item.get("vehicle_type") or "Chưa rõ"),
                    str(item.get("plate_color") or "Không rõ"),
                    str(track) if track is not None else "—", score))
    return out


def count_method(analytics, source):
    if source == "image":
        return None
    if analytics.get("method"):
        return analytics["method"]
    if source == "camera":
        return "camera_line_crossing" if analytics.get("counting_enabled") else "camera_unique_tracks"
    return "unique_tracks"
