"""Regression tests for Excel/PDF export. Uses synthetic test fixtures only."""
import re
import unittest
import zipfile
from datetime import datetime
from pathlib import Path
from app.config import OUTPUT_DIR
from app.reporting import export_report_excel, export_report_pdf, export_report_csv

START, END = datetime(2026,11,1), datetime(2026,11,6)

class TestReportingV24(unittest.TestCase):
    def setUp(self):
        self.files=[]
    def tearDown(self):
        for path in self.files:
            path.unlink(missing_ok=True)
    def add(self, p):
        path=Path(p); self.files.append(path)
        self.assertTrue(path.exists() and path.stat().st_size>500)
        self.assertEqual(path.parent.resolve(), OUTPUT_DIR.resolve())
        return path
    def test_empty_excel_no_series_crash(self):
        p=self.add(export_report_excel({'sessions':[],'details':[],'plates':[],'events':[]},START,END))
        with zipfile.ZipFile(p) as z:
            charts=[x for x in z.namelist() if re.fullmatch(r'xl/charts/chart\d+\.xml',x)]
            self.assertGreaterEqual(len(charts),7)
            for chart in charts:
                self.assertIn(b'<c:ser>',z.read(chart))
    def test_partial_records(self):
        b={'sessions':[{'id':1,'source_name':'x.jpg','source_type':'image','total_objects':1,'created_at':START}], 'details':[], 'plates':[], 'events':[]}
        self.add(export_report_excel(b, START,END))
        self.add(export_report_pdf(b, START,END))
    def test_csv_output_dir(self):
        self.add(export_report_csv({'sessions':[],'details':[],'plates':[],'events':[]},START,END))
    def test_pdf_output_dir(self):
        self.add(export_report_pdf({'sessions':[],'details':[],'plates':[],'events':[]},START,END))

if __name__=='__main__':
    unittest.main()
