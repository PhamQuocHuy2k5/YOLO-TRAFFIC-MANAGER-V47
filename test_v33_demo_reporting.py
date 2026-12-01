from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from app.video_session_report import write_video_session_report

class DemoV33ReportTests(unittest.TestCase):
    def test_vehicle_people_and_real_ocr_records(self):
        with tempfile.TemporaryDirectory() as td:
            rows = {'Xe tải': {'count': 5, 'avg_conf': .85}, 'Ô tô': {'count': 3,'avg_conf':.91},
                    'Xe máy': {'count': 2, 'avg_conf':.76}, 'Người':{'count':4,'avg_conf':.81}}
            plates=[{'track_id':21,'vehicle_type':'Ô tô','plate_text':'65A-123.45','plate_color':'Trắng',
                     'plate_confidence':.88,'ocr_confidence':.92,'consensus_strength':.83}]
            js, csv_path, xlsx = write_video_session_report(Path(td)/'output.mp4', 'videoA.mp4', rows, [],
                {'method':'unique_tracks','processed_frames':100},
                [{'track_id':21,'class_name':'Ô tô','frames_seen':15,'first_frame':0,'last_frame':99,'avg_confidence':.91}], plates)
            data=json.loads(js.read_text('utf8'))
            self.assertEqual(data['total_vehicles'],10)
            self.assertEqual(data['total_people'],4)
            self.assertEqual(data['total_count'],14)
            self.assertEqual(data['readable_plates_count'],1)
            self.assertEqual(data['license_plates'][0]['track_id'],21)
            self.assertEqual(data['crossing_events_count'],0)
            self.assertTrue(xlsx.stat().st_size>1000)
            import zipfile
            with zipfile.ZipFile(xlsx) as book:
                self.assertIsNone(book.testzip())
                workbook=book.read('xl/workbook.xml').decode('utf8')
                self.assertIn('Biển số',workbook)
    def test_empty_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            js,_,_=write_video_session_report(Path(td)/'empty.mp4','empty_source.mp4',{},[],{'method':'max_concurrent_fallback'})
            data=json.loads(js.read_text('utf8'))
            self.assertEqual(data['total_vehicles'],0)
            self.assertEqual(data['total_people'],0)
            self.assertIn('Ước lượng',data['count_method_description'])

if __name__=='__main__': unittest.main()
