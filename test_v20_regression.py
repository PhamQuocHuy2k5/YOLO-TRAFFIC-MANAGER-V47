"""V20 final regression tests; no physical camera/GPU/database required."""
import ast
from pathlib import Path
import unittest
try:
    import ultralytics
except ImportError:
    import sys, types
    stub = types.ModuleType('ultralytics')
    stub.YOLO = type('YOLO', (), {})
    sys.modules['ultralytics'] = stub
from app.anpr import PlateTracker, PlateObservation
ROOT = Path(__file__).parent

class V20RegressionTests(unittest.TestCase):
    def test_ocr_budget_prevents_unbounded_work(self):
        t = PlateTracker()
        for f in range(1, 19):
            self.assertTrue(t.should_read(123, f*15, 10, 6))
            t.mark_attempt(123, 'Xe máy', f*15)
        self.assertFalse(t.should_read(123, 1000, 10, 6))

    def test_consensus_not_cut_off_at_first_ocr(self):
        t = PlateTracker()
        p = PlateObservation('65A-123.45', 'Trắng', 'Thường', 0.91, 0.95)
        for f in (1, 15, 29, 43, 57, 71):
            self.assertTrue(t.should_read(5, f, 10, 6))
            t.mark_attempt(5, 'Ô tô', f)
            if f == 71: t.update(5, 'Ô tô', p, f)
        self.assertTrue(t.should_read(5, 85, 10, 6), 'One read does not yet establish stable plate')

    def test_gui_actions_are_fixed_and_synchronized(self):
        text = (ROOT/'app/gui.py').read_text(encoding='utf-8')
        ast.parse(text)
        self.assertIn('quickbar.grid(row=2, column=0', text)
        self.assertIn('self.quick_start_btn.configure(state="disabled" if processing else "normal")', text)
        self.assertIn('self.quick_stop_btn.configure(', text)
        self.assertIn('command=self._stop_active_source', text)

    def test_existing_modules_kept(self):
        for name in ('gui.py','anpr.py','detector.py','database.py','reporting.py','lane.py'):
            self.assertTrue((ROOT/'app'/name).exists())
        for name in ('test_v17_regression.py','test_v18_regression.py','test_v19_regression.py'):
            self.assertTrue((ROOT/name).exists())

if __name__ == '__main__': unittest.main()
