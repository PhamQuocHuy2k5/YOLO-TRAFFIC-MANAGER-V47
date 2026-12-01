import unittest
from app.crossing_v44 import SegmentCrossingCounter
from app.traffic_signs import TrafficSignDetector
from unittest.mock import patch
from pathlib import Path
import sys, tempfile, json, types
import numpy as np

class SegmentTests(unittest.TestCase):
    def box(self,x,y):return (x-10,y-24,x+10,y)
    def test_cross_both_directions(self):
        for ys,expected in [([20,23,42,52,65,69,75,78],'A→B'),([80,75,58,46,35,25,19,16],'B→A')]:
            c=SegmentCrossingCounter((0,50),(100,50),band_px=4,stable_frames=2,min_travel_px=12)
            got=[c.update(1,'Xe máy',self.box(40,y),i,.9) for i,y in enumerate(ys)]
            events=[e for e in got if e]
            self.assertEqual(len(events),1)
            self.assertEqual(events[0].direction,expected)
    def test_no_jitter_false_positives(self):
        c=SegmentCrossingCounter((0,50),(100,50),band_px=5,stable_frames=2)
        got=[c.update(1,'Xe máy',self.box(40,y),i,.9) for i,y in enumerate([40,42,48,51,49,52,46,47])]
        self.assertFalse(any(got))
    def test_no_outside_segment(self):
        c=SegmentCrossingCounter((0,50),(100,50),band_px=4,stable_frames=2)
        got=[c.update(1,'Ô tô',self.box(180,y),i,.9) for i,y in enumerate([20,22,70,73])]
        self.assertFalse(any(got))
    def test_no_double_count(self):
        c=SegmentCrossingCounter((0,50),(100,50),band_px=4,stable_frames=2)
        got=[c.update(1,'Ô tô',self.box(35,y),i,.9) for i,y in enumerate([20,22,70,74,25,20,74,78])]
        self.assertEqual(len([e for e in got if e]),1)
    def test_independent_vehicle_tracks(self):
        c=SegmentCrossingCounter((0,50),(100,50),band_px=4,stable_frames=2)
        got=[]
        for i,y in enumerate([20,22,70,74]):
            got.append(c.update(1,'Xe máy',self.box(40,y),i,.9))
            got.append(c.update(2,'Xe máy',self.box(45,y),i,.9))
        self.assertEqual(len([e for e in got if e]),2)
    def test_gap_resets(self):
        c=SegmentCrossingCounter((0,50),(100,50),band_px=4,stable_frames=2,max_gap_frames=3)
        got=[c.update(1,'Xe máy',self.box(40,y),i,.9) for i,y in [(1,20),(2,23),(20,74),(21,78)]]
        self.assertFalse(any(got))
    def test_reject_degenerate(self):
        with self.assertRaises(ValueError):SegmentCrossingCounter((0,0),(2,2))
class SignTests(unittest.TestCase):
    def test_56_label_mapping_and_model_output(self):
        class FakeScalar:
            def __init__(self,value):self.value=value
            def item(self):return self.value
        class FakeArray:
            def tolist(self):return [1.0,2.0,30.0,40.0]
        box=types.SimpleNamespace(cls=FakeScalar(0),conf=FakeScalar(.83),xyxy=[FakeArray()])
        class FakeModel:
            names={0:'P-102'}
            def __init__(self,path): pass
            def predict(self,*args,**kwargs):return [types.SimpleNamespace(boxes=[box])]
        with tempfile.TemporaryDirectory() as td:
            model=Path(td)/'vtsr_int8.onnx'; model.write_bytes(b'FAKE')
            (Path(td)/'label-mapping.json').write_text(json.dumps({'P-102':'Cấm đi ngược chiều'}),encoding='utf-8')
            with patch.dict(sys.modules,{'ultralytics':types.SimpleNamespace(YOLO=FakeModel)}):
                sign=TrafficSignDetector(model,device='cpu')
                got=sign.predict(np.zeros((64,64,3),dtype=np.uint8))
                self.assertEqual(got[0].label,'Cấm đi ngược chiều')
                self.assertEqual(got[0].raw_class,'P-102')

if __name__=='__main__':unittest.main()
