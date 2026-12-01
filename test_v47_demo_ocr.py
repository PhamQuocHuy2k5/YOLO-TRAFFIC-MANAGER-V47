"""Synthetic pipeline regression tests. No real detector accuracy claims."""
from __future__ import annotations
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np

try:
    import ultralytics  # noqa: F401
except ImportError:
    sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=lambda p: None)

from app.anpr import PlateRecognizer, PlateObservation


class _Tensor:
    def __init__(self, value): self.value=value
    def tolist(self): return list(self.value)
    def item(self): return self.value


class _Box:
    def __init__(self, coords, confidence=.91):
        self.xyxy=[_Tensor(coords)]
        self.conf=[_Tensor(confidence)]


class DemoOcrTests(unittest.TestCase):
    def test_retry_missing_vehicle_even_when_two_boxes_detected_globally(self):
        class Detector:
            def __init__(self): self.calls=0
            def predict(self, crop, **kwargs):
                self.calls += 1
                if crop.shape[:2] == (800,1200):
                    # Two genuine boxes, BOTH in vehicle 0. Global count equals
                    # vehicle count but the second vehicle is unassigned.
                    boxes=[_Box((100,400,155,430)), _Box((180,420,240,450))]
                elif crop.shape[1] < 500 and crop.shape[0] < 600:
                    boxes=[_Box((80,180,145,211))]
                else:
                    boxes=[]
                return [types.SimpleNamespace(boxes=boxes)]
        frame = np.zeros((800,1200,3), dtype=np.uint8)
        vehicles=[((50,250,550,700),'Ô tô'), ((680,230,1080,700),'Xe máy')]
        detector=Detector()
        r=PlateRecognizer()
        r.settings.update({'compute_device':'cpu','anpr_global_plate_size':960,
            'anpr_global_max_plates':30,'anpr_multi_tile_enabled':True,
            'anpr_multi_tile_min_side':1400,'anpr_targeted_retry_enabled':True,
            'anpr_targeted_retry_max':5,'anpr_plate_conf':.2})
        obs=PlateObservation('65A-12345','Trắng','',.91,.88)
        with patch.object(r,'_load_detector',return_value=detector), \
             patch.object(r,'recognize_vehicle_crop',return_value=obs):
            result=r.recognize_frame_multi(frame,vehicles,high_accuracy=True)
        self.assertEqual(set(result),{0,1})
        self.assertEqual(detector.calls,2)  # original + one targeted ROI

    def test_targeted_retry_can_be_disabled(self):
        class Detector:
            def __init__(self): self.calls=0
            def predict(self, crop, **kwargs):
                self.calls+=1
                return [types.SimpleNamespace(boxes=[_Box((100,300,155,335))])]
        model=Detector(); r=PlateRecognizer()
        r.settings.update({'anpr_multi_tile_enabled':False,'anpr_targeted_retry_enabled':True})
        with patch.object(r,'_load_detector',return_value=model), \
             patch.object(r,'recognize_vehicle_crop',return_value=PlateObservation('','Không xác định','',.8,0)):
            r.recognize_frame_multi(np.zeros((800,1200,3),np.uint8),
                [((50,200,550,700),'Ô tô'),((680,200,1080,700),'Xe máy')],True)
        self.assertEqual(model.calls,1)

    def test_no_fake_plate_without_plate_detector(self):
        r=PlateRecognizer()
        with patch.object(r,'_load_detector',return_value=None):
            output=r.recognize_frame_multi(np.zeros((800,1200,3),np.uint8),
                [((50,200,550,700),'Ô tô')],True)
        self.assertEqual(output,{})

if __name__ == '__main__':
    unittest.main()
