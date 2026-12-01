"""V42 offline regression tests; synthetic images only, not accuracy metrics."""
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

try:
    import ultralytics
except ImportError:
    sys.modules['ultralytics'] = types.SimpleNamespace(YOLO=type('YOLO', (), {}))

from app.smart_preprocess import assess_image, improve_visibility
from app.detector import TrafficDetector
from app.config import get_app_settings


def dark_scene():
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    image[:] = (32, 32, 32)
    cv2.rectangle(image, (70, 70), (310, 210), (70, 70, 70), -1)
    cv2.rectangle(image, (100, 115), (270, 165), (11, 11, 11), -1)
    return image


def bright_scene():
    image = dark_scene().astype(np.float32) * 2.9 + 25
    return np.clip(image, 0, 255).astype(np.uint8)


class FakeScalar:
    def __init__(self, value): self.value = value
    def item(self): return self.value


class FakeBox:
    def __init__(self, name_id, conf, coords):
        self.cls = [FakeScalar(name_id)]
        self.conf = [FakeScalar(conf)]
        self.xyxy = [types.SimpleNamespace(tolist=lambda: list(coords))]


class FakeBoxes(list):
    def __init__(self, pairs, ids):
        super().__init__(pairs)
        self.id = [FakeScalar(v) for v in ids] if ids is not None else None


class FakeModel:
    def __init__(self): self.calls = []
    def predict(self, source, **kwargs):
        self.calls.append(source.copy())
        return [types.SimpleNamespace(boxes=[], names={})]


class V42OfflineTests(unittest.TestCase):
    def test_dark_image_triggers_retry(self):
        s = assess_image(dark_scene())
        self.assertTrue(s.retry_recommended)
        self.assertEqual(s.reason, 'anh_thieu_sang')

    def test_bright_scene_no_extra_inference(self):
        self.assertFalse(assess_image(bright_scene()).retry_recommended)

    def test_blank_image_no_fake_information(self):
        self.assertFalse(assess_image(np.zeros((200, 320, 3), dtype=np.uint8)).retry_recommended)

    def test_clahe_preserves_dimensions_and_changes_dark_scene(self):
        image = dark_scene()
        changed = improve_visibility(image, assess_image(image))
        self.assertEqual(changed.shape, image.shape)
        self.assertGreater(float(np.mean(changed)), float(np.mean(image)))
        self.assertFalse(np.array_equal(changed, image))

    def test_image_inference_original_plus_retry_and_log(self):
        settings = dict(get_app_settings())
        settings.update(anpr_enabled=False, lane_detection_enabled=False,
                        image_tiling=False, smart_image_retry_enabled=True)
        model = FakeModel()
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / 'dark.png'
            self.assertTrue(cv2.imwrite(str(source), dark_scene()))
            detector = TrafficDetector()
            detector.runtime_anpr_enabled = False
            detector.runtime_lane_enabled = False
            with patch('app.detector.get_app_settings', return_value=settings), \
                 patch('app.detector.OUTPUT_DIR', Path(tmp)), \
                 patch.object(detector, 'load_model', return_value=model):
                detector.detect_image(source, confidence=0.4)
            self.assertEqual(len(model.calls), 2)
            self.assertTrue(np.array_equal(model.calls[0], dark_scene()))
            self.assertTrue(detector.last_analytics['image_quality']['extra_inference'])

    def test_can_disable_second_pass(self):
        settings = dict(get_app_settings())
        settings.update(anpr_enabled=False, lane_detection_enabled=False,
                        image_tiling=False, smart_image_retry_enabled=False)
        model = FakeModel()
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/'dark.png'
            cv2.imwrite(str(source), dark_scene())
            detector=TrafficDetector()
            detector.runtime_anpr_enabled=False
            detector.runtime_lane_enabled=False
            with patch('app.detector.get_app_settings', return_value=settings), \
                 patch('app.detector.OUTPUT_DIR', Path(tmp)), \
                 patch.object(detector, 'load_model', return_value=model):
                detector.detect_image(source)
            self.assertEqual(len(model.calls), 1)

    def test_strict_dedup_removes_nearly_identical_vehicle_ids(self):
        boxes = FakeBoxes([
            FakeBox(7,.92,(10,10,110,110)),
            FakeBox(2,.79,(12,11,112,111)),
        ],[3,4])
        result=types.SimpleNamespace(boxes=boxes,names={7:'truck',2:'car'})
        self.assertEqual(TrafficDetector._duplicate_tracked_indices(result),{1})

    def test_dedup_keeps_person_on_motorcycle(self):
        boxes=FakeBoxes([
            FakeBox(0,.91,(10,10,110,110)),
            FakeBox(3,.84,(11,11,112,112)),
        ],[7,8])
        result=types.SimpleNamespace(boxes=boxes,names={0:'person',3:'motorcycle'})
        self.assertEqual(TrafficDetector._duplicate_tracked_indices(result),set())

    def test_dedup_keeps_adjacent_and_partially_overlapping_vehicles(self):
        boxes=FakeBoxes([
            FakeBox(7,.91,(10,10,110,110)),
            FakeBox(7,.87,(40,10,140,110)),
        ],[3,4])
        result=types.SimpleNamespace(boxes=boxes,names={7:'truck'})
        self.assertEqual(TrafficDetector._duplicate_tracked_indices(result),set())

    def test_no_tracking_ids_never_dedups(self):
        boxes=FakeBoxes([FakeBox(7,.91,(10,10,110,110))],None)
        result=types.SimpleNamespace(boxes=boxes,names={7:'truck'})
        self.assertEqual(TrafficDetector._duplicate_tracked_indices(result),set())

    def test_ocr_priority_prefers_sharp_crop_at_same_attempt_count(self):
        frame=np.zeros((250,450,3),dtype=np.uint8)
        rng=np.random.default_rng(0)
        frame[100:200,250:400]=rng.integers(0,255,(100,150,3),dtype=np.uint8)
        empty=types.SimpleNamespace(get=lambda tid:None)
        dull=(15000,1,'Ô tô',(10,10,160,210))
        sharp=(15000,2,'Ô tô',(250,10,400,210))
        self.assertLess(TrafficDetector._anpr_priority(frame, sharp, empty),
                        TrafficDetector._anpr_priority(frame, dull, empty))

    def test_ocr_priority_fairness_first(self):
        frame=np.zeros((250,450,3),dtype=np.uint8)
        frame[:,250:]=np.random.default_rng(1).integers(0,255,(250,200,3),dtype=np.uint8)
        tracker=types.SimpleNamespace(get=lambda tid:types.SimpleNamespace(attempts=3 if tid==2 else 0))
        dull=(15000,1,'Ô tô',(10,10,160,210))
        sharp=(15000,2,'Ô tô',(250,10,400,210))
        self.assertLess(TrafficDetector._anpr_priority(frame, dull, tracker),
                        TrafficDetector._anpr_priority(frame, sharp, tracker))


if __name__=='__main__': unittest.main()
