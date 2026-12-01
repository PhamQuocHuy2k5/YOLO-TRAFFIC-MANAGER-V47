"""Quality-focused regressions (no model weights needed)."""
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from app.violation_engine import OptionalHelmetDetector, HelmetEvidenceTracker
from app.config import get_app_settings

class AccuracyProfileTests(unittest.TestCase):
    def test_helmet_predict_uses_configured_resolution(self):
        fake = MagicMock()
        fake.names = {0:'helmet',1:'no_helmet'}
        fake.predict.return_value=[MagicMock(boxes=[])]
        with patch('pathlib.Path.is_file',return_value=True), patch('ultralytics.YOLO',return_value=fake):
            detector=OptionalHelmetDetector('models/helmet.pt', image_size=820)
            self.assertEqual(detector.image_size, 832)
            self.assertEqual(detector.predict('frame'), [])
        self.assertEqual(fake.predict.call_args.kwargs['imgsz'],832)
    def test_helmet_resolution_clamped(self):
        fake=MagicMock(); fake.names={0:'helmet',1:'no_helmet'}
        with patch('pathlib.Path.is_file',return_value=True), patch('ultralytics.YOLO',return_value=fake):
            self.assertEqual(OptionalHelmetDetector('models/helmet.pt',image_size=2000).image_size,1024)
            self.assertEqual(OptionalHelmetDetector('models/helmet.pt',image_size=50).image_size,320)
    def test_missing_model_produces_error_not_guess(self):
        with self.assertRaises(FileNotFoundError):
            OptionalHelmetDetector('no_such_helmet_model.pt')
    def test_conflicting_helmet_observation_resets_warning(self):
        t=HelmetEvidenceTracker(min_hits=3)
        self.assertEqual(t.update(1,{7:'no_helmet'}),[])
        self.assertEqual(t.update(2,{7:'helmet'}),[])
        self.assertEqual(t.update(3,{7:'no_helmet'}),[])
        self.assertEqual(t.update(4,{7:'no_helmet'}),[])
        self.assertEqual(t.update(5,{7:'no_helmet'}),[7])
    def test_profile_keeps_class_thresholds(self):
        conf = get_app_settings()
        self.assertEqual(conf['violation_helmet_imgsz'],832)
        self.assertGreaterEqual(conf['cpu_video_size'],768)

if __name__ == '__main__': unittest.main()
