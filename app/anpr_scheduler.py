"""V46 fair, bounded scheduling for OCR on busy video frames.

This module schedules only *actually tracked* vehicles. It cannot create plate
boxes or OCR values and does not claim increased accuracy without ground truth.
Pure Python so fairness can be unit-tested without YOLO, GPU or image files.
"""
from __future__ import annotations
from typing import Callable, Sequence


def choose_video_ocr_candidates(
    candidates: Sequence[tuple], tracker, frame_index: int, limit: int,
    quality_key: Callable[[tuple], tuple] | None = None,
) -> list[tuple]:
    """Return <=limit unique tracked vehicles, prioritizing under-served tracks.

    Order is: fewest previous attempts, oldest previous attempt frame, then
    optional existing sharpness/size ranking. A crop becoming sharp later gets
    repeated chances (subject to the caller's should_read budget).
    Only submitted jobs increment attempts; a full async queue must not spend
    attempt budget on jobs that were never accepted.
    """
    limit = max(0, int(limit))
    if not limit:
        return []
    by_track: dict[int, tuple] = {}
    for item in candidates:
        if len(item) < 4:
            continue
        area, tid = item[:2]
        try:
            tid = int(tid)
            area = float(area)
        except (TypeError, ValueError):
            continue
        if area <= 0 or tid < 0:
            continue
        if tid not in by_track or area > float(by_track[tid][0]):
            by_track[tid] = item

    def ranking(item):
        rec = tracker.get(int(item[1])) if tracker is not None else None
        attempts = max(0, int(getattr(rec, 'attempts', 0))) if rec else 0
        last_frame = int(getattr(rec, 'last_frame', -10_000)) if rec else -10_000
        # Smaller last_frame => the track has waited longer.
        # The quality heuristic breaks ties, it must not starve new IDs.
        q = quality_key(item) if quality_key else (-float(item[0]),)
        if not isinstance(q, tuple):
            q = (q,)
        return (attempts, last_frame, *q, int(item[1]))

    return sorted(by_track.values(), key=ranking)[:limit]
