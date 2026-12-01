"""V19 focused regression tests; no trained weights or display required."""
import ast
import sys
import types
import unittest
from pathlib import Path
try:
    import ultralytics
except ImportError:
    stub=types.ModuleType("ultralytics")
    stub.YOLO=type("YOLO", (), {})
    sys.modules["ultralytics"]=stub
from app.anpr import PlateRecognizer, PlateTracker, PlateObservation

class V19Tests(unittest.TestCase):
    def test_car_plate_eight_and_nine_chars(self):
        self.assertTrue(PlateRecognizer._pattern_matches_vehicle("65A-123.45", "Ô tô"))
        self.assertTrue(PlateRecognizer._pattern_matches_vehicle("51G1-234.56", "Ô tô"))
        self.assertFalse(PlateRecognizer._pattern_matches_vehicle("NOTAPLATE", "Ô tô"))
    def test_two_line_motorcycle_plate(self):
        self.assertTrue(PlateRecognizer._pattern_matches_vehicle("59T1-234.56", "Xe máy"))
    def test_unverified_plate_not_published(self):
        tracker = PlateTracker()
        tracker.mark_attempt(7, "Ô tô", 1)
        tracker.update(7, "Ô tô", PlateObservation("65A-123.45", "Trắng", "Thường", .95, .95), 1)
        self.assertEqual(tracker.live_records(), [])
    def test_gui_structure_and_syntax(self):
        src=(Path(__file__).parent/"app/gui.py").read_text(encoding="utf-8")
        ast.parse(src)
        self.assertIn('"data": self._create_data_page()',src)
        self.assertIn('right = ctk.CTkScrollableFrame(',src)
        self.assertIn('if self._processing_active:',src)
        self.assertIn('self.current_source_type = "image"\n            self.current_file',src)
        self.assertIn('self.current_source_type = "video"\n            self.current_file',src)

if __name__ == "__main__": unittest.main()
