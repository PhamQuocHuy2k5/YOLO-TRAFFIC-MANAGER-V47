"""Static regression for stop-state UX and PDF charts, not real GPU/UI validation."""
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent
class TestV25(unittest.TestCase):
    def test_stop_states(self):
        t=(ROOT/'app/gui.py').read_text(encoding='utf-8')
        for marker in ('DỪNG (CHƯA CHẠY)', 'ĐANG DỪNG...', 'DỪNG XỬ LÝ', 'if self.image_stop_event.is_set():'):
            self.assertIn(marker,t)
    def test_pdf_chart_sections(self):
        t=(ROOT/'app/reporting.py').read_text(encoding='utf-8')
        self.assertIn('Cơ cấu phiên nhận diện theo nguồn đầu vào',t)
        self.assertIn('Điểm tin cậy trung bình theo loại phương tiện',t)
        self.assertIn('NHÓM 2 — BÁO CÁO',t)
if __name__=='__main__':unittest.main()
