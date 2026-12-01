import unittest
from tools.audit_demo_release import report

class DemoReadinessTests(unittest.TestCase):
    def test_audit_preserves_missing_weights_as_missing(self):
        x = report()
        self.assertIn('helmet', x['weights'])
        self.assertIsInstance(x['weights']['helmet']['present'], bool)
        self.assertIn('phone_use', x['weights'])
        self.assertTrue(all(x['source_files'].values()))

    def test_traffic_signs_not_reenabled(self):
        from pathlib import Path
        gui = (Path(__file__).resolve().parent/'app'/'gui.py').read_text(encoding='utf-8')
        self.assertIn('self.phone_var', gui)
        self.assertNotIn('self.sign_var', gui)

if __name__ == '__main__': unittest.main()
