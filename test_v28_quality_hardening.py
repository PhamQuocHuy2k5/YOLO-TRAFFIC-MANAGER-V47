"""Regression tests for live lane aging and malformed sign model results."""
import tempfile
import types
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from app.lane import RoadMarkingDetector
from app.traffic_signs import TrafficSignDetector

class QualityHardeningTests(unittest.TestCase):
    def test_lane_ages_out_after_missing_frames(self):
        lane = RoadMarkingDetector(max_missing_frames=2, smoothing=0)
        lane._left = np.array([20, 99, 30, 50], dtype=np.float32)
        blank = np.zeros((120, 180, 3), dtype=np.uint8)
        lane.detect(blank)
        self.assertIsNotNone(lane._left)
        lane.detect(blank)
        lane.detect(blank)
        self.assertIsNone(lane._left)

    def test_reset_clears_lane_age(self):
        lane = RoadMarkingDetector(max_missing_frames=0)
        lane._right = np.array([1,2,3,4], dtype=np.float32)
        lane._right_missing = 8
        lane.reset()
        self.assertEqual(lane._right_missing, 0)
        self.assertIsNone(lane._right)

    def test_crosswalk_does_not_create_fake_stopline(self):
        lane = RoadMarkingDetector()
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        with patch.object(lane, '_detect_crosswalk', return_value=(True, .9, 160)):
            result = lane.detect(frame)
        self.assertTrue(result.crosswalk)
        self.assertIsNone(result.stop_line_y)

    def test_invalid_sign_boxes_skipped(self):
        class S:
            def __init__(self,n): self.n=n
            def item(self):return self.n
        class A:
            def __init__(self,n):self.n=n
            def tolist(self):return self.n
        class B:
            def __init__(self, box):
                self.cls=S(0);self.conf=S(.91);self.xyxy=[A(box)]
        class Model:
            names={0:'stop'}
            def __init__(self,*a):pass
            def predict(self,*a,**kw):return [types.SimpleNamespace(boxes=[B([-30,-10,500,500]),B([22,5,5,30]),B([float('nan'),1,3,4])])]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt';path.touch()
            with patch.dict(sys.modules,{'ultralytics':types.SimpleNamespace(YOLO=Model)}):
                det=TrafficSignDetector(path)
                found=det.predict(np.zeros((50,60,3),dtype=np.uint8))
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].xyxy,(0,0,60,50))

if __name__=='__main__':unittest.main()
