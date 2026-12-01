"""V27 smoke tests (không thay thế thử nghiệm Windows/GPU/SQL)."""
import unittest
from pathlib import Path
from app.config import get_app_settings

class V27Smoke(unittest.TestCase):
    def test_person_enabled_in_default_settings(self):
        cfg = get_app_settings()
        self.assertFalse(cfg['vehicle_only'])
        self.assertLessEqual(cfg['class_conf']['person'], 0.4)

    def test_pdf_has_executive_summary_and_metric_disclaimer(self):
        s = (Path(__file__).parent/'app'/'reporting.py').read_text(encoding='utf-8')
        self.assertIn('TÓM TẮT ĐIỀU HÀNH', s)
        self.assertIn('KHÔNG phải tỷ lệ nhận diện đúng',s)

    def test_sign_ui_replaced_by_phone_use(self):
        s = (Path(__file__).parent/'app'/'gui.py').read_text(encoding='utf-8')
        self.assertIn('self.phone_var', s)
        self.assertNotIn('self.sign_var', s)

if __name__=='__main__': unittest.main()
