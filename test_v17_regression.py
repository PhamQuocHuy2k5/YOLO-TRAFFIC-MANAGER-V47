"""V17 regression tests. No weights, webcam or SQL Server required."""
import sys
import types
import unittest
from concurrent.futures import Future
try:
    import ultralytics
except ImportError:
    fake = types.ModuleType('ultralytics')
    fake.YOLO = type('YOLO', (), {})
    sys.modules['ultralytics'] = fake
from app.anpr import PlateTracker, PlateObservation, AsyncPlateWorker
from app.config import get_app_settings
import numpy as np


def record(tracker, tid, text, frame, confidence=0.95):
    tracker.mark_attempt(tid, 'Ô tô', frame)
    tracker.update(tid, 'Ô tô', PlateObservation(text, 'Trắng', 'Thông thường', .95, confidence), frame)

class V17Tests(unittest.TestCase):
    def test_single_read_not_verified(self):
        tracker = PlateTracker()
        record(tracker, 1, '65A-123.45', 1, .99)
        self.assertEqual(tracker.live_records(), [])

    def test_multiple_exact_reads_verified(self):
        tracker = PlateTracker()
        for i in range(3): record(tracker, 1, '65A-123.45', 10*i)
        self.assertEqual(tracker.live_records()[0]['plate_text'], '65A-123.45')

    def test_no_synthetic_plate_via_position_voting(self):
        tracker = PlateTracker()
        for i, t in enumerate(['65A-123.45', '65A-123.46', '65A-123.47']):
            record(tracker, 1, t, i*10, .60)
        r = tracker.get(1)
        self.assertIn(r.stable_text, {'65A-123.45','65A-123.46','65A-123.47'})
        self.assertEqual(tracker.live_records(), [])

    def test_two_identical_one_different_not_enough(self):
        tracker = PlateTracker()
        for i, t in enumerate(['65A-123.45', '65A-123.45', '65A-123.46']):
            record(tracker, 1, t, 10*i)
        self.assertEqual(tracker.live_records(), [])

    def test_async_never_overwrites_uncollected(self):
        class Dummy: 
            def recognize_vehicle_crop(self, image, vehicle_type):
                return None
        worker = AsyncPlateWorker(Dummy(), max_workers=1)
        try:
            self.assertTrue(worker.submit(1,'Ô tô',np.zeros((5,5,3),dtype=np.uint8),1,(0,0)))
            worker.pending[1][0].result(timeout=5)
            self.assertFalse(worker.submit(1,'Ô tô',np.zeros((5,5,3),dtype=np.uint8),2,(0,0)))
            self.assertEqual(worker.collect()[0].frame_index, 1)
            self.assertTrue(worker.submit(1,'Ô tô',np.zeros((5,5,3),dtype=np.uint8),2,(0,0)))
        finally:
            worker.close(wait=True)

if __name__ == '__main__': unittest.main(verbosity=2)
