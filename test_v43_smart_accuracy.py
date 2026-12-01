"""V43 deterministic regression tests; no checkpoint, GPU, camera, SQL needed."""
from __future__ import annotations
import sys, types, unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np
try:
    import ultralytics
except ImportError:
    sys.modules['ultralytics'] = types.SimpleNamespace(YOLO=lambda path: None)
    import ultralytics

from app.multi_plate import match_plates_to_vehicles
from app.anpr import PlateRecognizer, PlateObservation
from app.violation_engine import OptionalHelmetDetector, resolve_helmet_heads, aggregate_helmet_observations


class V43AccuracyTests(unittest.TestCase):
    def test_two_distinct_plates_in_one_frame(self):
        vehicles = [(5, 10, 160, 210), (220, 20, 380, 220)]
        plates = [(40, 140, 115, 173, .84), (261, 170, 334, 198, .77)]
        match = match_plates_to_vehicles(vehicles, plates)
        self.assertEqual(set(match), {0, 1})
        self.assertEqual(match[0], plates[0])
        self.assertEqual(match[1], plates[1])

    def test_duplicate_global_plate_not_used_for_multiple_vehicles(self):
        vehicles = [(5, 10, 160, 210), (220, 20, 380, 220)]
        plate = (40, 140, 115, 173, .84)
        self.assertEqual(len(match_plates_to_vehicles(vehicles, [plate, plate])), 1)

    def test_ambiguous_overlapping_vehicles_refuse_guess(self):
        vehicles = [(0,0,240,210), (0,0,240,210)]
        self.assertEqual(match_plates_to_vehicles(vehicles,[(50,130,120,160,.9)]), {})

    def test_bad_boxes_cannot_corrupt_matching(self):
        vehicles=[(10,10,60,60)]
        self.assertEqual(match_plates_to_vehicles(vehicles,[(20,20,15,30,.9)]),{})
        self.assertEqual(match_plates_to_vehicles(vehicles,[(20,20,30,30,float('nan'))]),{})

    def test_color_classes_are_plate_background_not_vehicle_color(self):
        # Values chosen within accepted HSV ranges and representative BGR tones.
        colors={'Trắng':(238,238,238),'Vàng':(0,225,240),'Xanh':(190,95,15),'Đỏ':(15,15,215)}
        for name,bgr in colors.items():
            with self.subTest(name=name):
                plate=np.zeros((45,110,3),dtype=np.uint8)
                plate[:]=bgr
                self.assertEqual(PlateRecognizer._classify_color(plate)[0],name)
        unclear=np.zeros((45,110,3),dtype=np.uint8); unclear[:]=(99,99,99)
        self.assertEqual(PlateRecognizer._classify_color(unclear)[0],'Không xác định')

    def test_color_can_be_reported_without_fabricating_ocr(self):
        pr=PlateRecognizer(); pr.settings['anpr_min_vehicle_width']=40
        crop=np.full((180,240,3),(0,225,240),dtype=np.uint8)
        with patch.object(pr,'_plate_candidates',return_value=[(65,108,165,146,.88)]), \
             patch.object(pr,'_plate_quality_score',return_value=88.), \
             patch.object(pr,'_ocr',return_value=('',0.0)):
            obs=pr.recognize_vehicle_crop(crop,'Xe máy',high_accuracy=True,allow_color_only=True)
        self.assertIsNotNone(obs)
        self.assertEqual(obs.text,'')
        self.assertEqual(obs.plate_color,'Vàng')
        self.assertEqual(obs.ocr_confidence,0.0)

    def test_global_detector_maps_two_plates_to_right_vehicle(self):
        class Tensor:
            def __init__(self,x): self.x=x
            def tolist(self): return list(self.x)
            def item(self): return self.x
            def __getitem__(self,i): return self
        class Box:
            def __init__(self, rect, conf):
                self.xyxy=[Tensor(rect)]; self.conf=[Tensor(conf)]
        class FakeModel:
            def predict(self,frame,**kwargs):
                return [types.SimpleNamespace(boxes=[
                    Box([30,120,100,150],.87),Box([230,130,300,160],.83)])]
        pr=PlateRecognizer()
        with patch.object(pr,'_load_detector',return_value=FakeModel()), \
             patch.object(pr,'recognize_vehicle_crop',side_effect=[
                 PlateObservation('65A-123.45','Trắng','',.87,.90),
                 PlateObservation('65B-456.78','Vàng','',.83,.86)]):
            result=pr.recognize_frame_multi(np.zeros((240,350,3),np.uint8),[
                ((5,5,170,220),'Ô tô'),((205,5,345,220),'Ô tô')])
        self.assertEqual(len(result),2)
        self.assertEqual(result[0].text,'65A-123.45')
        self.assertEqual(result[1].text,'65B-456.78')

    def test_sunhat_only_is_not_safety_helmet_or_no_helmet(self):
        person={1:(0,0,100,220)}
        cap={'type':'sun_hat','xyxy':[30,12,65,42],'confidence':.93}
        self.assertEqual(resolve_helmet_heads(person,[cap])[1]['type'],'sun_hat')
        self.assertEqual(resolve_helmet_heads(person,[cap,dict(cap,type='helmet')]),{})
        linked={8:[1]}
        suspected,_=aggregate_helmet_observations(linked,person,[cap,dict(cap,type='no_helmet')])
        self.assertNotEqual(suspected.get(8),'no_helmet')

    def test_three_class_model_support_via_explicit_label(self):
        class Model:
            names={0:'helmet',1:'no_helmet',2:'sun_hat'}
        with TemporaryDirectory() as d:
            p=Path(d)/'helmet.pt';p.write_bytes(b'fake-model')
            with patch.object(ultralytics,'YOLO',return_value=Model()):
                detector=OptionalHelmetDetector(p)
            self.assertIn('sun_hat',detector.sunhat)
            self.assertIn('helmet',detector.positive)

    def test_binary_model_does_not_claim_sunhat(self):
        class Model:
            names={0:'helmet',1:'no_helmet'}
        with TemporaryDirectory() as d:
            p=Path(d)/'helmet.pt'; p.write_bytes(b'fake-model')
            with patch.object(ultralytics,'YOLO',return_value=Model()):
                detector=OptionalHelmetDetector(p)
            self.assertFalse(set(detector.names.values()) & detector.sunhat)


if __name__=='__main__':
    unittest.main()

class V43OfflineMetricTests(unittest.TestCase):
    def test_metrics_not_confused_with_confidence(self):
        from tools.evaluate_v43_accuracy import evaluate
        rows=[
            {'image_id':'A','task':'headwear','gt':'helmet','pred':'helmet'},
            {'image_id':'B','task':'headwear','gt':'sun_hat','pred':'helmet'},
            {'image_id':'A','task':'plate_color','gt':'Vàng','pred':'Vàng'},
            {'image_id':'A','task':'plate_text','gt':'65A12345','pred':'65A12345'},
            {'image_id':'A','task':'plate_text','gt':'65B98765','pred':''},
        ]
        report=evaluate(rows)['metrics']
        self.assertEqual(report['headwear']['accuracy'],0.5)
        self.assertEqual(report['plate_color']['accuracy'],1.0)
        self.assertEqual(report['plate_text']['exact_match_rate'],0.5)
        self.assertEqual(report['plate_text']['multi_plate_all_correct_rate'],0.0)

class V43VideoColorTests(unittest.TestCase):
    def test_two_observations_allow_color_without_character_guess(self):
        from app.anpr import PlateTracker
        tracker=PlateTracker()
        obs=PlateObservation('', 'Vàng', 'Nền vàng', .90, 0.0, (2,2,50,25))
        tracker.update(99, 'Xe máy', obs, 1)
        self.assertFalse(tracker.get(99).has_stable_color)
        self.assertFalse(tracker.live_records())
        tracker.update(99, 'Xe máy', obs, 15)
        self.assertTrue(tracker.get(99).has_stable_color)
        row=tracker.live_records()[0]
        self.assertEqual(row['plate_text'],'')
        self.assertEqual(row['plate_color'],'Vàng')
        self.assertEqual(row['ocr_confidence'],0.0)

    def test_unknown_or_conflicting_colors_do_not_stabilize(self):
        from app.anpr import PlateTracker
        tr=PlateTracker()
        for frame,color in enumerate(('Vàng','Trắng','Không xác định','Xanh')):
            tr.update(6,'Ô tô',PlateObservation('',color,'',.90,0.0),frame*15)
        self.assertFalse(tr.get(6).has_stable_color)
