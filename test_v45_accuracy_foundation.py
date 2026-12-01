"""Synthetic unit tests; these are NOT real-world accuracy benchmarks."""
from __future__ import annotations
import unittest
from unittest.mock import patch
import types
import sys
import numpy as np
try:
    import ultralytics
except ImportError:
    sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=lambda path: None)
from app.anpr import PlateRecognizer, PlateObservation
from app.violation_engine import headwear_class_capabilities


class V45Tests(unittest.TestCase):
    def test_headwear_binary_model_is_not_three_way(self):
        cap = headwear_class_capabilities({0:'helmet', 1:'no_helmet'})
        self.assertFalse(cap['supports_three_way_labels'])
        self.assertTrue(cap['warning'])
        full = headwear_class_capabilities({0:'helmet',1:'no_helmet',2:'sun_hat'})
        self.assertTrue(full['supports_three_way_labels'])

    def test_missing_headwear_class_is_not_three_way(self):
        self.assertFalse(headwear_class_capabilities(['helmet','hat'])['supports_three_way_labels'])

    def test_overlapping_tiles_find_two_real_plate_boxes(self):
        class Tensor:
            def __init__(self, x): self.x=x
            def tolist(self): return list(self.x)
            def item(self): return self.x
        class Box:
            def __init__(self, coords):
                self.xyxy=[Tensor(coords)]
                self.conf=[Tensor(.91)]
        class FakeDetector:
            def __init__(self): self.calls=0
            def predict(self, crop, **kwargs):
                self.calls += 1
                # Whole frame predicts nothing; tiled crops have additional detail.
                if crop.shape[1] > 2000:
                    boxes=[]
                else:
                    pixel = int(crop[0,0,0])
                    boxes = ([Box((300,700,380,740))] if pixel==11 else
                             [Box((736,524,816,564))] if pixel==44 else [])
                return [types.SimpleNamespace(boxes=boxes)]
        frame = np.zeros((1600,2400,3),dtype=np.uint8)
        frame[0,0,0]=11
        frame[576,864,0]=44
        # 2x2 tiles: tile_w=1536, tile_h=1024, bottom right starts (864,576).
        vehicles=[((100,300,650,1100),'Xe máy'),((1450,850,2200,1500),'Ô tô')]
        model=FakeDetector()
        pr=PlateRecognizer()
        pr.settings.update({'compute_device':'cpu', 'anpr_plate_conf':.2,
                            'anpr_global_plate_size':960,'anpr_global_max_plates':30,
                            'anpr_multi_tile_enabled':True,'anpr_multi_tile_min_side':1400})
        with patch.object(pr,'_load_detector',return_value=model), \
             patch.object(pr,'recognize_vehicle_crop',side_effect=[
                 PlateObservation('65A-12345','Trắng','',.9,.9),
                 PlateObservation('65B-67890','Vàng','',.9,.9)]):
            results=pr.recognize_frame_multi(frame,vehicles,high_accuracy=True)
        self.assertEqual({k:v.text for k,v in results.items()}, {0:'65A-12345',1:'65B-67890'})
        self.assertGreater(model.calls,1)

    def test_tiles_disabled_keeps_single_global_pass(self):
        class FakeDetector:
            def __init__(self): self.calls=0
            def predict(self,*args,**kwargs):
                self.calls += 1
                return [types.SimpleNamespace(boxes=[])]
        model=FakeDetector()
        pr=PlateRecognizer()
        pr.settings['anpr_multi_tile_enabled']=False
        with patch.object(pr,'_load_detector',return_value=model):
            result=pr.recognize_frame_multi(np.zeros((1600,2400,3),np.uint8),
                [((0,0,500,1000),'Ô tô'),((1200,0,2100,1200),'Xe máy')],high_accuracy=True)
        self.assertEqual(result,{})
        self.assertEqual(model.calls,1)


if __name__=='__main__': unittest.main()
