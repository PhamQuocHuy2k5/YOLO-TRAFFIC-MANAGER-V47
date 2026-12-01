"""V46 offline tests: model label safety, fair OCR scheduling, and measurement."""
import sys
import types
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

try:
    import ultralytics
except ImportError:
    # Tests never instantiate real models; no internet/GPU required.
    ul = types.ModuleType('ultralytics')
    ul.YOLO=lambda *a,**k: None
    sys.modules['ultralytics']=ul

from app.anpr_scheduler import choose_video_ocr_candidates
from app.violation_engine import OptionalHelmetDetector, resolve_helmet_heads
from tools.evaluate_v46 import evaluate


class FakeRecord:
    def __init__(self, attempts, frame):
        self.attempts=attempts
        self.last_frame=frame


class FakeTracker:
    def __init__(self): self.records={}
    def get(self, tid):return self.records.get(tid)


class V46Tests(unittest.TestCase):
    def test_fair_video_ocr_scans_more_than_one_vehicle_over_time(self):
        track=FakeTracker()
        entries=[(80000.0,1,'Xe máy',(0,0,100,80)),
                 (40000.0,2,'Xe máy',(0,0,80,50)),
                 (30000.0,3,'Ô tô',(0,0,60,50))]
        chosen=choose_video_ocr_candidates(entries,track,10,1)
        self.assertEqual(len(chosen),1)
        first=chosen[0][1]
        track.records[first]=FakeRecord(1,10)
        second=choose_video_ocr_candidates(entries,track,20,1)[0][1]
        self.assertNotEqual(first,second)
        track.records[second]=FakeRecord(1,20)
        third=choose_video_ocr_candidates(entries,track,30,1)[0][1]
        self.assertEqual({first,second,third},{1,2,3})

    def test_scheduler_deduplicates_tracks_and_honors_limit(self):
        entries=[(50,4,'car',(0,0,1,1)),(70,4,'car',(0,0,2,2)),
                 (10,5,'car',(0,0,2,2)),(-20,6,'car',(0,0,2,2))]
        chosen=choose_video_ocr_candidates(entries,FakeTracker(),1,2)
        self.assertEqual(len(chosen),2)
        self.assertEqual({x[1] for x in chosen},{4,5})
        self.assertEqual(next(x[0] for x in chosen if x[1]==4),70)
        self.assertEqual(choose_video_ocr_candidates(entries,FakeTracker(),1,0),[])

    def test_binary_headwear_becomes_unknown(self):
        class FakePredictBox:
            cls=types.SimpleNamespace(item=lambda:0)
            xyxy=[types.SimpleNamespace(tolist=lambda:[1,2,20,21])]
            conf=types.SimpleNamespace(item=lambda:0.98)
        class FakeModel:
            names={0:'helmet',1:'no_helmet'}
            def predict(self,*a,**k):return [types.SimpleNamespace(boxes=[FakePredictBox()])]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt';path.write_bytes(b'test-only')
            with patch('ultralytics.YOLO',return_value=FakeModel()):
                detector=OptionalHelmetDetector(path)
            items=detector._predict_crop(object())
            self.assertEqual(items[0]['type'],'unknown')
            self.assertEqual(resolve_helmet_heads({1:(0,0,40,80)},items),{})

    def test_three_way_headwear_retains_real_model_labels(self):
        class FakePredictBox:
            cls=types.SimpleNamespace(item=lambda:2)
            xyxy=[types.SimpleNamespace(tolist=lambda:[1,2,20,21])]
            conf=types.SimpleNamespace(item=lambda:0.97)
        class FakeModel:
            names={0:'helmet',1:'no_helmet',2:'sun_hat'}
            def predict(self,*a,**k):return [types.SimpleNamespace(boxes=[FakePredictBox()])]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt';path.write_bytes(b'test-only')
            with patch('ultralytics.YOLO',return_value=FakeModel()):
                detector=OptionalHelmetDetector(path)
            self.assertEqual(detector._predict_crop(object())[0]['type'],'sun_hat')

    def test_ground_truth_metrics_do_not_invent_improvement(self):
        self.assertEqual(evaluate([])['headwear']['status'],'NO_GROUND_TRUTH')
        rows=[{'image_id':'A','headwear_gt':'helmet','headwear_pred':'helmet',
               'plate_gt':'65A12345','plate_pred':'65A-12345','color_gt':'yellow','color_pred':'yellow'},
              {'image_id':'A','headwear_gt':'sun_hat','headwear_pred':'unknown',
               'plate_gt':'65B67890','plate_pred':'','color_gt':'white','color_pred':'unknown'}]
        results=evaluate(rows)
        self.assertEqual(results['headwear']['accuracy'],0.5)
        self.assertEqual(results['ocr']['exact_string_match'],0.5)
        self.assertEqual(results['ocr']['multi_plate_exact_match_all'],0.0)
        self.assertEqual(results['ocr']['images_with_2plus_visible_plates'],1)


if __name__=='__main__':unittest.main()
