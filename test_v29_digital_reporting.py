"""Kiểm thử xuất báo cáo số; dữ liệu fixtures là minh hoạ, không phải kết quả YOLO thực tế."""
import json
import unittest
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from app.reporting import _build_summary, _build_trend, _digital_insights, export_report_excel, export_report_json, export_report_pdf, export_report_csv

START, END = datetime(2026, 11, 1), datetime(2026, 11, 6)
FIXTURE = {
    'sessions':[{'id':1,'source_name':'camera01','source_type':'camera','total_objects':4,'created_at':START}],
    'details':[{'detection_id':1,'source_name':'camera01','class_name':'car','quantity':2,'avg_confidence':.88,'created_at':START},
               {'detection_id':1,'source_name':'camera01','class_name':'person','quantity':1,'avg_confidence':.84,'created_at':START},
               {'detection_id':1,'source_name':'camera01','class_name':'unknown','quantity':1,'avg_confidence':.49,'created_at':START}],
    'plates':[], 'events':[]}

class DigitalReportTests(unittest.TestCase):
    def test_narrative_separates_person_vehicle_unknown(self):
        sumry=_build_summary(FIXTURE)
        trend,_=_build_trend(FIXTURE,START,END)
        data=_digital_insights(FIXTURE,sumry,trend,START,END)
        self.assertEqual(data['counters']['Số người (lượt ghi nhận)'],1)
        self.assertEqual(data['counters']['Số phương tiện (lượt ghi nhận)'],2)
        self.assertEqual(data['counters']['Nhóm khác/chưa phân loại'],1)
        self.assertIn('Confidence KHÔNG phải tỷ lệ nhận diện đúng', ' '.join(data['paragraphs']))

    def test_empty_narrative_does_not_invent_counts(self):
        bundle={k:[] for k in FIXTURE}
        data=_digital_insights(bundle,_build_summary(bundle),[],START,END)
        self.assertTrue(data['empty'])
        self.assertIn('Chưa có bản ghi',data['paragraphs'][0])

    def test_export_json_traceable(self):
        path=Path(export_report_json(FIXTURE,START,END))
        try:
            payload=json.loads(path.read_text('utf8'))
            self.assertEqual(payload['summary']['total_objects'],4)
            self.assertEqual(payload['quality_counters']['Số người (lượt ghi nhận)'],1)
            self.assertEqual(payload['records']['details'][0]['class_name'],'car')
            self.assertEqual(payload['schema_version'],'1.0')
        finally: path.unlink(missing_ok=True)

    def test_excel_contains_executive_tab_and_pdf(self):
        xlsx=Path(export_report_excel(FIXTURE,START,END))
        pdf=Path(export_report_pdf(FIXTURE,START,END))
        csv=Path(export_report_csv(FIXTURE,START,END))
        try:
            with ZipFile(xlsx) as z:
                workbook=z.read('xl/workbook.xml').decode()
                self.assertIn('Điều hành số',workbook)
                self.assertIn('Dashboard',workbook)
            self.assertTrue(pdf.stat().st_size>1000)
            self.assertIn('DIỄN GIẢI',csv.read_text('utf-8-sig'))
        finally:
            for p in (xlsx,pdf,csv):p.unlink(missing_ok=True)
