"""Regression tests for V41 logic. No real AI checkpoints or SQL required."""
import sys, types, unittest
from unittest.mock import patch
import numpy as np
try:
    import ultralytics
except ImportError:
    sys.modules['ultralytics']=types.SimpleNamespace(YOLO=type('YOLO',(),{}))
from app.anpr import PlateRecognizer, PlateTracker, PlateObservation
from app.violation_engine import OptionalHelmetDetector, resolve_helmet_heads
from app.visual_labels import icon_image, draw_traffic_box
from app.detector import TrafficDetector
from app.config import get_app_settings

class V41Tests(unittest.TestCase):
    def test_quality_mode(self):
        s=get_app_settings(); self.assertTrue(s['anpr_quality_image_mode']); self.assertGreaterEqual(s['anpr_quality_image_limit'],3)

    def test_plate_retry_offset_and_real_confidence(self):
        r=PlateRecognizer(); calls=[]
        class Model:
            def predict(self, crop, **kwargs):
                calls.append(crop.shape[:2])
                box=types.SimpleNamespace(xyxy=np.array([[10,12,95,35]]),conf=np.array([.51]))
                return [types.SimpleNamespace(boxes=[] if len(calls)==1 else [box])]
        with patch.object(r,'_load_detector',return_value=Model()),patch.object(r,'_cuda_available',return_value=False):
            out=r._plate_candidates(np.zeros((200,240,3),dtype=np.uint8), high_accuracy=True)
        self.assertEqual(calls,[(200,240),(124,240)])
        self.assertEqual(out,[(10,88,95,111,.51)])

    def test_red_color(self):
        plate=np.zeros((45,100,3),dtype=np.uint8); plate[:,:,2]=200
        self.assertEqual(PlateRecognizer._classify_color(plate)[0],'Đỏ')

    def test_multiple_head_labels_count_once(self):
        people={1:(10,10,60,150)}
        a={'type':'helmet','xyxy':[20,12,40,40],'confidence':.61}
        b=dict(a,confidence=.82)
        self.assertEqual(resolve_helmet_heads(people,[a,b]),{1:b})
        self.assertEqual(resolve_helmet_heads(people,[a,dict(b,type='no_helmet')]),{})

    def test_head_ambiguous_not_assigned(self):
        people={1:(10,10,60,150),2:(12,10,62,160)}
        self.assertEqual(resolve_helmet_heads(people,[{'type':'helmet','xyxy':[20,12,40,40],'confidence':.9}]),{})

    def test_helmet_roi_remap(self):
        obj=OptionalHelmetDetector.__new__(OptionalHelmetDetector); obj.image_size=832
        def fake(crop, offset=(0,0),size=None):
            if size is None:return []
            x,y=offset
            return [{'type':'helmet','xyxy':[x+15,y+15,x+35,y+35],'confidence':.75}]
        with patch.object(obj,'_predict_crop',side_effect=fake) as p:
            out=obj.predict(np.zeros((300,300,3),dtype=np.uint8),{1:(100,100,150,250)})
        self.assertEqual(p.call_count,2); self.assertEqual(out[0]['confidence'],.75)
        self.assertEqual(set(resolve_helmet_heads({1:(100,100,150,250)},out)),{1})

    def test_icon_and_vietnamese_overlay(self):
        for kind in ('car','truck','bus','person','motorcycle','bicycle'):
            self.assertIsNotNone(icon_image(kind).getbbox())
            frame=np.zeros((100,200,3),dtype=np.uint8)
            draw_traffic_box(frame,kind,(0,0,80,80),.91,(120,180,250))
            self.assertGreater(int(frame.sum()),0)

    def test_confidence_belongs_to_selected_plate(self):
        t=PlateTracker()
        for i in range(4): t.update(1,'Ô tô',PlateObservation('65A-123.45','Trắng','',.75,.75),i)
        t.update(1,'Ô tô',PlateObservation('65A-123.46','Trắng','',.99,.99),5)
        rec=t.get(1).as_dict()
        self.assertEqual(rec['plate_text'],'65A-123.45'); self.assertEqual(rec['ocr_confidence'],.75)

    def test_unconfirmed_plate_not_drawn(self):
        t=PlateTracker(); t.update(1,'Ô tô',PlateObservation('65A-123.45','Trắng','',.90,.90),1)
        frame=np.zeros((100,200,3),dtype=np.uint8)
        TrafficDetector._draw_plate_tracks(frame,{1:(1,1,80,80)},t)
        self.assertEqual(int(frame.sum()),0)

if __name__=='__main__': unittest.main()
