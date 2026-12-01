"""V18 regression tests: no actual model weights/GPU/download required."""
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np

try:
    import ultralytics
except ImportError:
    fake = types.ModuleType('ultralytics')
    fake.YOLO = type('YOLO', (), {})
    sys.modules['ultralytics'] = fake

from app.gpu_profile import choose_default_model, safe_inference_size
from app.anpr import PlateRecognizer
from app.config import get_app_settings
from app.detector import TrafficDetector


class TestV18(unittest.TestCase):
    def test_gpu_model_by_vram(self):
        self.assertEqual(choose_default_model('yolo11m.pt','yolo11s.pt',None),'yolo11s.pt')
        self.assertEqual(choose_default_model('yolo11m.pt','yolo11s.pt',4.0),'yolo11n.pt')
        self.assertEqual(choose_default_model('yolo11m.pt','yolo11s.pt',8.0),'yolo11s.pt')
        self.assertEqual(choose_default_model('yolo11m.pt','yolo11s.pt',12.0),'yolo11m.pt')

    def test_safe_resolution_clamp(self):
        self.assertEqual(safe_inference_size(960,4),640)
        self.assertEqual(safe_inference_size(960,6),768)
        self.assertEqual(safe_inference_size(960,8),960)
        self.assertEqual(safe_inference_size(1280,12),1280)

    def test_heuristic_disabled_when_detector_sees_nothing(self):
        recognizer = PlateRecognizer()
        recognizer.settings['anpr_heuristic_fallback'] = False
        class Empty:
            boxes = []
        class Model:
            def predict(self,*args,**kwargs):
                return [Empty()]
        with patch.object(recognizer,'_load_detector',return_value=Model()), patch.object(
            recognizer,'_heuristic_plate_boxes',side_effect=AssertionError('false plate fallback')):
            self.assertEqual(recognizer._plate_candidates(np.zeros((100,180,3),dtype=np.uint8)),[])

    def test_heuristic_retained_without_model(self):
        recognizer = PlateRecognizer()
        with patch.object(recognizer,'_load_detector',return_value=None), patch.object(
            recognizer,'_heuristic_plate_boxes',return_value=[(5,5,60,22,0.6)]) as fallback:
            self.assertEqual(len(recognizer._plate_candidates(np.zeros((100,180,3),dtype=np.uint8))),1)
            fallback.assert_called_once()

    def test_config_v18_setting(self):
        self.assertFalse(get_app_settings()['anpr_heuristic_fallback'])

    def test_runtime_clamps_cuda_for_low_vram(self):
        detector = TrafficDetector()
        detector.inference_device = 0
        with patch('app.gpu_profile.gpu_vram_gb',return_value=4.0):
            settings=get_app_settings()
            self.assertLessEqual(detector._runtime_tuning(settings,'video')['infer_size'],640)


if __name__ == '__main__':
    unittest.main(verbosity=2)
