import unittest
from pathlib import Path
from app.config import get_app_settings


class CpuPerformanceConfigTest(unittest.TestCase):
    def test_cpu_image_anpr_budget(self):
        settings = get_app_settings()
        self.assertEqual(settings['image_anpr_max_vehicles_cpu'], 2)
        self.assertEqual(settings['anpr_max_candidates_cpu'], 2)
        self.assertTrue(settings['anpr_early_accept_cpu'])

    def test_gpu_quality_settings_preserved(self):
        settings = get_app_settings()
        self.assertEqual(settings['image_anpr_max_vehicles_cuda'], 12)
        self.assertTrue(settings['image_anpr_high_accuracy_cuda'])

    def test_anpr_can_still_be_disabled_from_gui(self):
        src = (Path(__file__).parent / 'app' / 'gui.py').read_text(encoding='utf-8')
        self.assertIn('self._active_anpr = bool(self.anpr_var.get())', src)
        self.assertIn('self.detector.runtime_anpr_enabled = self._active_anpr', src)

if __name__ == '__main__':
    unittest.main()
