"""Stop-button regression tests without running a graphical window or loading YOLO weights."""
import ast
from pathlib import Path
import unittest
ROOT = Path(__file__).parent

class StopButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gui = (ROOT/'app/gui.py').read_text(encoding='utf-8')
        cls.detector = (ROOT/'app/detector.py').read_text(encoding='utf-8')
        cls.gt = ast.parse(cls.gui)
        cls.dt = ast.parse(cls.detector)

    def test_image_stop_callback_wired(self):
        self.assertIn('self.image_stop_event = threading.Event()', self.gui)
        self.assertIn('stop_callback=self.image_stop_event.is_set', self.gui)
        self.assertIn('command=self.stop_image', self.gui)
        self.assertIn('elif self._processing_active:\n            self.stop_image()', self.gui)

    def test_image_cancelled_before_database_save(self):
        worker = next(n for n in ast.walk(self.gt) if isinstance(n,ast.FunctionDef) and n.name=='_run_detection')
        source=ast.get_source_segment(self.gui, worker)
        self.assertLess(source.index('raise DetectionCancelled('),source.index('self.db.save_detection('))
        self.assertIn('except DetectionCancelled:',source)

    def test_detector_checks_during_ocr(self):
        func=next(n for n in ast.walk(self.dt) if isinstance(n,ast.FunctionDef) and n.name=='detect_image')
        source=ast.get_source_segment(self.detector,func)
        self.assertIn('stop_callback: Callable[[], bool]',source)
        self.assertIn('raise DetectionCancelled',source)
        self.assertIn('for idx, det in enumerate(selected):\n                check_stop()',source)
        self.assertIn('check_stop()\n        output_path',source)

    def test_video_camera_callbacks_retained(self):
        self.assertIn('stop_callback=self.video_stop_event.is_set',self.gui)
        self.assertIn('stop_callback=self.camera_stop_event.is_set',self.gui)
        self.assertIn('user_stopped = (', self.gui)

if __name__=='__main__': unittest.main()
