"""Smoke tests for safe optional helmet feature (no real checkpoint required)."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from app.violation_engine import OptionalHelmetDetector, HelmetEvidenceTracker, aggregate_helmet_observations


class HelmetFeatureTests(TestCase):
    def test_no_weights_never_predicts_helmet(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                OptionalHelmetDetector(Path(d) / 'helmet.pt')

    def test_head_to_rider_association(self):
        linked={12:[31]}; people={31:[10,10,80,200]}
        labels=[{'xyxy':[30,15,55,45], 'type':'no_helmet','confidence':.9}]
        observations, conf=aggregate_helmet_observations(linked,people,labels)
        self.assertEqual(observations[12], 'no_helmet')
        self.assertEqual(conf[12], .9)

    def test_unknown_not_warning(self):
        evidence=HelmetEvidenceTracker(min_hits=2)
        self.assertEqual(evidence.update(1,{3:'no_helmet'}), [])
        self.assertEqual(evidence.update(2,{3:'helmet'}), [])
        self.assertEqual(evidence.update(3,{3:'no_helmet'}), [])
        self.assertEqual(evidence.update(4,{3:'no_helmet'}), [3])
        self.assertEqual(evidence.update(5,{3:'no_helmet'}), [])

    def test_disconnected_model_not_downloaded_automatically(self):
        import inspect
        from app import violation_engine
        src=inspect.getsource(violation_engine.OptionalHelmetDetector.__init__)
        self.assertIn('path.is_file()',src)
        self.assertNotIn('urlopen',src)
