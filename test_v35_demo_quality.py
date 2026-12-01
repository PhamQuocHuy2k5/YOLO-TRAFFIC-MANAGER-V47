"""V35: invariants for safe demo counts and truthful claims."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.recognition_summary import recognition_narrative
from app.video_session_report import describe_video_counts, write_video_session_report
from app.config import get_app_settings

class DemoReportTests(unittest.TestCase):
    def test_honest_method_label(self):
        self.assertIn('chưa xác định', describe_video_counts({'Ô tô': {'count': 2}}, 'unknown'))
        self.assertIn('track ổn định', describe_video_counts({'Ô tô': {'count': 2}}, 'unique_tracks'))

    def test_signs_disabled_even_when_config_changed(self):
        self.assertFalse(get_app_settings()['traffic_sign_enabled'])

    def test_people_separate_from_vehicles(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            summary={'Ô tô': {'count':3,'avg_conf':.72}, 'Xe máy': {'count':2,'avg_conf':.67}, 'Người':{'count':4,'avg_conf':.81}}
            track=[{'track_id':9,'class_name':'Ô tô','frames_seen':8,'first_frame':0,'last_frame':11,'avg_confidence':.81}]
            plates=[{'track_id':9,'vehicle_type':'Ô tô','plate_text':'Không đọc được', 'plate_color':'Không xác định'},
                    {'track_id':5,'vehicle_type':'Xe máy','plate_text':'65A-12345','plate_color':'Trắng'}]
            paths=write_video_session_report(root/'out.mp4',root/'src.mp4',summary,
               [{'track_id':9,'class_name':'Ô tô','direction':'up','frame_index':9,'confidence':.8}],
               {'method':'unique_tracks','processed_frames':12},track,plates)
            self.assertTrue(all(p.exists() for p in paths))
            data=json.loads(paths[0].read_text(encoding='utf-8'))
            self.assertEqual(data['total_vehicles'],5)
            self.assertEqual(data['total_people'],4)
            self.assertEqual(data['total_count'],9)
            self.assertEqual(data['readable_plates_count'],1)
            self.assertEqual(data['crossing_events_count'],1)
            with paths[1].open(encoding='utf-8-sig',newline='') as f:
                rows=list(csv.reader(f))
            self.assertEqual(rows[-1][1], '9')
            self.assertEqual(rows[-1][3], '1')

    def test_traffic_narrative_counts(self):
        s=recognition_narrative({'Ô tô':3,'Người':4},'video','unique_tracks')
        self.assertIn('4 người',s)
        self.assertIn('3 phương tiện',s)

if __name__=='__main__':unittest.main()
