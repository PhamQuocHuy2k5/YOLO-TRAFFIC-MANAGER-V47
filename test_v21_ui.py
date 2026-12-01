"""Static regression checks: no GPU or desktop session required."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
GUI = ROOT / 'app' / 'gui.py'

class V21UITests(unittest.TestCase):
    def test_syntax_and_methods(self):
        tree = ast.parse(GUI.read_text(encoding='utf-8'))
        names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        for method in ('refresh_stats','_stats_chart','_setup_app_icon',
                       '_create_detect_page','_create_history_page','_create_data_page'):
            self.assertIn(method, names)

    def test_logo_asset_exists(self):
        from PIL import Image
        with Image.open(ROOT / 'assets/yolo_traffic_logo.png') as icon:
            self.assertEqual(icon.size, (256, 256))

    def test_statistics_not_synthetic(self):
        text=GUI.read_text(encoding='utf-8')
        self.assertIn('self.db.get_statistics()', text)
        self.assertIn('self.db.get_history(limit=1000)', text)
        self.assertIn('không phản ánh tỷ lệ nhận diện đúng', text)
        self.assertIn('SỐ PHIÊN THEO NGÀY', text)

    def test_existing_menu_and_source_handlers(self):
        text=GUI.read_text(encoding='utf-8')
        for token in ('Nhóm 2','Báo cáo Xử lý ảnh','choose_camera','choose_video',
                      'start_detection','open_report_export_dialog'):
            self.assertIn(token, text)

if __name__=='__main__':
    unittest.main()
