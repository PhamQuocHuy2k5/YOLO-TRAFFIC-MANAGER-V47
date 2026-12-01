from __future__ import annotations
import csv
import json
import tempfile
import unittest
from pathlib import Path

from app.video_session_report import describe_video_counts, write_video_session_report


class VideoSessionReportTests(unittest.TestCase):
    def test_separate_tracks_from_crossings(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "processed.mp4"
            summary = {"Người": {"count": 2, "avg_conf": 0.76},
                       "Xe máy": {"count": 3, "avg_conf": 0.81},
                       "Ô tô": {"count": 1, "avg_conf": 0.90}}
            events = [{"track_id": 5, "class_name": "Xe máy", "direction": "A→B", "frame_index": 42, "confidence": 0.8, "x": 120.0}]
            analytics = {"method": "unique_tracks", "processed_frames": 90,
                         "video_fps": 30, "processed_seconds": 3,
                         "direction_counts": {"A→B": 1}, "stopped_early": False}
            pjson, pcsv, pxlsx = write_video_session_report(video, "input.mp4", summary, events, analytics)
            self.assertTrue(pxlsx.exists())
            self.assertGreater(pxlsx.stat().st_size, 1000)
            data = json.loads(pjson.read_text(encoding="utf-8"))
            self.assertEqual(data["total_count"], 6)
            self.assertEqual(data["crossing_events_count"], 1)
            self.assertEqual(data["counts_by_class"]["Xe máy"]["count"], 3)
            with pcsv.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[-1][1], "6")
            self.assertEqual(rows[-1][3], "1")

    def test_short_clip_method_is_explicit(self):
        text = describe_video_counts({"Người": {"count": 2}}, "max_concurrent_fallback")
        self.assertIn("đồng thời", text)
        self.assertIn("2 người", text)

    def test_empty_video_report(self):
        with tempfile.TemporaryDirectory() as folder:
            p, c, x = write_video_session_report(Path(folder)/"empty.mp4", "input.mp4", {}, [], {"method": "max_concurrent_fallback"})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["total_count"], 0)
            self.assertTrue(c.exists())
            self.assertTrue(x.exists())


if __name__ == "__main__":
    unittest.main()
