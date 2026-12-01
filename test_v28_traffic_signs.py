"""V28 tests: no weights required, exercise real optional sign adapter with a mocked model."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from app.config import get_app_settings
from app.traffic_signs import TrafficSignDetector, SignDetection


class Scalar:
    def __init__(self, n): self.n = n
    def item(self): return self.n


class Array:
    def __init__(self, values): self.values = values
    def tolist(self): return self.values


class Box:
    cls = Scalar(0)
    conf = Scalar(0.91)
    xyxy = [Array([10, 20, 90, 100])]


class FakeModel:
    names = {0: 'stop', 1: 'speed_limit_40'}
    def __init__(self, file): self.file = file
    def predict(self, frame, **kwargs):
        self.kwargs = kwargs
        return [types.SimpleNamespace(boxes=[Box()])]


class TrafficSignV28(unittest.TestCase):
    def test_config_supports_explicit_opt_in(self):
        self.assertIsInstance(get_app_settings()['traffic_sign_enabled'], bool)

    def test_missing_model_is_explicit(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Thiếu model biển báo'):
            TrafficSignDetector('models/v28_missing_sign_weights.pt')

    def test_optional_load_and_model_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / 'trusted_sign_model.pt'
            local.write_bytes(b'mock fixture, not AI weights')
            fake = types.SimpleNamespace(YOLO=FakeModel)
            with patch.dict(sys.modules, {'ultralytics': fake}):
                detector = TrafficSignDetector(local, 0.45, 960)
                results = detector.predict(np.zeros((150,150,3), dtype=np.uint8))
                self.assertEqual(results[0].label, 'Dừng lại')
                self.assertEqual(results[0].xyxy, (10, 20, 90, 100))
                self.assertAlmostEqual(results[0].confidence, 0.91)
                output = detector.draw(np.zeros((150,150,3), dtype=np.uint8), results)
                self.assertTrue(np.any(output != 0))

    def test_preserves_unknown_class_label(self):
        self.assertEqual(SignDetection('custom', 0.7, (1,2,3,4), 'custom').raw_class, 'custom')

    def test_v47_phone_replaces_signs_in_gui(self):
        project = Path(__file__).parent
        ui = (project / 'app/gui.py').read_text(encoding='utf-8')
        engine = (project / 'app/detector.py').read_text(encoding='utf-8')
        config = (project / 'config.ini').read_text(encoding='utf-8')
        self.assertIn('self.phone_var', ui)
        self.assertNotIn('self.sign_var', ui)
        self.assertIn('phone_use_model = models/phone_use.pt', config)
        self.assertIn('PhoneUseDetector', engine)



if __name__ == '__main__': unittest.main()
