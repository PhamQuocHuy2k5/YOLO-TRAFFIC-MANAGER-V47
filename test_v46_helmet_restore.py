"""Regression tests for V46 complete helmet-UI and candidate restoration (mock weights only)."""
import sys,types,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import ultralytics
except ImportError:
    ultralytics=types.ModuleType('ultralytics')
    ultralytics.YOLO=lambda *a,**k: None
    sys.modules['ultralytics']=ultralytics
from app.violation_engine import OptionalHelmetDetector,resolve_helmet_heads,aggregate_helmet_observations

class FakeBox:
    def __init__(self,index=0,confidence=.82):
        self.cls=types.SimpleNamespace(item=lambda:index)
        self.xyxy=[types.SimpleNamespace(tolist=lambda:[10,5,30,25])]
        self.conf=types.SimpleNamespace(item=lambda:confidence)
class FakeModel:
    def __init__(self,names,index=0):
        self.names={i:n for i,n in enumerate(names)}
        self.index=index
    def predict(self,*a,**kw):
        return [types.SimpleNamespace(boxes=[FakeBox(self.index)])]
class RestoreHelmetTests(unittest.TestCase):
    def build(self,names,index=0,show=False):
        from tempfile import TemporaryDirectory
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        p=Path(self.temp.name)/'helmet.pt'; p.write_bytes(b'fake-test-checkpoint')
        with patch('ultralytics.YOLO',return_value=FakeModel(names,index)):
            return OptionalHelmetDetector(p,show_binary_helmet_candidate=show)
    def test_binary_positive_is_visible_only_with_explicit_opt_in(self):
        d=self.build(['helmet','no_helmet'],show=True)
        result=d._predict_crop(object())[0]
        self.assertEqual(result['type'],'helmet')
        self.assertTrue(result['tentative'])
        self.assertIn('cannot_exclude_sun_hat',result['reason'])
        persons={1:(0,0,40,80)}
        self.assertEqual(resolve_helmet_heads(persons,[result])[1]['type'],'helmet')
    def test_default_binary_behavior_still_unknown(self):
        d=self.build(['helmet','no_helmet'])
        self.assertEqual(d._predict_crop(object())[0]['type'],'unknown')
    def test_binary_negative_is_never_called_violation(self):
        d=self.build(['helmet','no_helmet'],index=1,show=True)
        result=d._predict_crop(object())[0]
        self.assertEqual(result['type'],'unknown')
        self.assertEqual(resolve_helmet_heads({1:(0,0,40,80)},[result]),{})
        observations,_=aggregate_helmet_observations({11:[1]},{1:(0,0,40,80)},[result])
        self.assertNotIn('no_helmet',observations.values())
    def test_three_class_helmet_keeps_confirmed_model_label(self):
        d=self.build(['helmet','no_helmet','sun_hat'],show=True)
        result=d._predict_crop(object())[0]
        self.assertEqual(result['type'],'helmet')
        self.assertNotIn('tentative',result)
    def test_sunhat_has_own_three_way_label(self):
        d=self.build(['helmet','no_helmet','sun_hat'],index=2,show=True)
        self.assertEqual(d._predict_crop(object())[0]['type'],'sun_hat')
if __name__=='__main__':unittest.main()
