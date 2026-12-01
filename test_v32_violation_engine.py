import csv
import json
import tempfile
import unittest
from pathlib import Path
from app.config import get_app_settings
from app.violation_engine import associate_riders, MotorcycleOccupancyTracker, export_review_events, OptionalHelmetDetector

class V32Tests(unittest.TestCase):
    def test_occupancy_safe_off_and_helmet_switch_boolean(self):
        s=get_app_settings()
        self.assertFalse(s['violation_occupancy_enabled'])
        # Demo may pre-enable optional helmet inference; missing model must
        # still be treated as unknown by app.detector (not a violation).
        self.assertIsInstance(s['violation_helmet_enabled'], bool)
    def test_associate_single_motorcycle(self):
        bikes={7:(100,150,200,220)}
        people={1:(115,80,145,190),2:(150,85,190,195)}
        self.assertEqual(associate_riders(bikes,people),{7:[1,2]})
    def test_no_double_assign_for_ambiguous_overlapping_bikes(self):
        bikes={7:(100,150,200,220),8:(102,150,202,220)}
        people={1:(115,80,145,190)}
        self.assertEqual(associate_riders(bikes,people),{})
    def test_3_plus_requires_multiple_frames_and_one_event(self):
        bikes={7:(100,150,200,220)}
        people={1:(115,80,145,190),2:(150,85,175,195),3:(175,90,195,198)}
        tracker=MotorcycleOccupancyTracker(min_consecutive=3)
        for frame in range(6):tracker.update(frame,bikes,people)
        self.assertEqual(len(tracker.events),1)
        self.assertEqual(tracker.events[0]['status'],'can_xac_minh')
        self.assertNotIn('violation_confirmed',tracker.events[0])
    def test_one_or_two_riders_no_flag(self):
        t=MotorcycleOccupancyTracker(2)
        for i in range(10):t.update(i,{7:(100,150,200,220)},{1:(115,80,145,190),2:(150,85,175,195)})
        self.assertFalse(t.events)
    def test_no_model_no_claim(self):
        with self.assertRaises(FileNotFoundError):OptionalHelmetDetector('/path/absent/helmet.pt')
    def test_report_output(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'demo.mp4';events=[{'type':'suspect','track_id':1,'frame_index':20,'status':'can_xac_minh'}]
            j,c=export_review_events(path,events)
            self.assertEqual(json.loads(j.read_text('utf8'))['events'],events)
            with c.open(encoding='utf-8-sig',newline='') as f:self.assertEqual(list(csv.DictReader(f))[0]['track_id'],'1')

if __name__=='__main__':unittest.main()
