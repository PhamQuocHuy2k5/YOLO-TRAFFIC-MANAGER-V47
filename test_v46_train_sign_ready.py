import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tools'))
from train_headwear_v46 import inspect_dataset, ALLOWED

class TrainingAndDisplayTests(unittest.TestCase):
  def test_labels(self):
    self.assertEqual(ALLOWED,['helmet','sun_hat','no_helmet'])
  def test_display_semantics(self):
    content=(ROOT/'app'/'detector.py').read_text(encoding='utf-8')
    policy=(ROOT/'app'/'violation_engine.py').read_text(encoding='utf-8')
    from app.violation_engine import headwear_display_label
    self.assertEqual(headwear_display_label("helmet", True)[0], "Có mũ - chưa rõ loại")
    self.assertEqual(headwear_display_label("helmet", False)[0], "Có mũ - bảo hiểm")
    self.assertEqual(headwear_display_label("sun_hat")[0], "Có mũ - nón thường")
    self.assertIn('headwear_display_label', content)
  def test_empty_data_cannot_train(self):
    s,e=inspect_dataset(ROOT/'dataset'/'headwear',minimum_train=1,minimum_eval=1)
    self.assertTrue(e)
  def test_phone_use_replaces_traffic_sign_default(self):
    content=(ROOT/'config.ini').read_text(encoding='utf-8')
    self.assertIn('phone_use_model = models/phone_use.pt', content)
    self.assertNotIn('traffic_sign_model = models/vtsr_int8.onnx', content)

if __name__=='__main__': unittest.main()
