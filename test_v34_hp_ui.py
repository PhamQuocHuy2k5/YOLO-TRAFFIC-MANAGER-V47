import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent

class TestHPDemoUI(unittest.TestCase):
    def test_title_has_no_version(self):
        code = (ROOT / 'app/gui.py').read_text(encoding='utf-8')
        self.assertIn('self.title(APP_NAME)', code)
        self.assertIn('def _build_app_header', code)
        self.assertIn('text="YOLO Traffic Manager"', code)
        self.assertNotIn('text="YOLO Traffic Manager — V33.1"', code)

    def test_hp_replaces_sts(self):
        code = (ROOT / 'app/gui.py').read_text(encoding='utf-8')
        self.assertIn('text="HP"', code)
        self.assertNotIn('STS', code)
        self.assertNotIn('Công nghệ, hiện đại', code)

    def test_core_workflows_kept(self):
        code = (ROOT / 'app/gui.py').read_text(encoding='utf-8')
        for method in ('choose_image','choose_video','start_detection',
                       'check_database_now','open_report_export_dialog'):
            self.assertIn('self.' + method, code)

if __name__ == '__main__':
    unittest.main()
