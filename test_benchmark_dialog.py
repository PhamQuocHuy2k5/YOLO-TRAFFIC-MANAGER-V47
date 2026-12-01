import tempfile
import unittest
from pathlib import Path
from app.benchmark_dialog import build_command

class BenchmarkDialogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.ann=self.root/'labels.json'; self.ann.write_text('{}')
        self.values=dict(annotations=str(self.ann),images=str(self.root),dataset='Test source',split='val',classes='car,motorcycle',models='yolo11n.pt,yolo11s.pt',sizes='640 768',device='auto',confidence='0.38',mapping='')
    def test_dataset_check(self):
        cmd=build_command(self.values,self.root,True); self.assertIn('--check-only',cmd); self.assertIn(str(self.ann),cmd)
    def test_missing_dataset(self):
        self.values['annotations']=''; self.assertRaises(ValueError,build_command,self.values,self.root)
    def test_locked_test(self):
        self.values['split']='test'; self.assertRaises(ValueError,build_command,self.values,self.root)
        self.values.update(models='yolo11s.pt',sizes='640'); self.assertNotIn('--check-only',build_command(self.values,self.root))
    def test_invalid_size(self):
        self.values['sizes']='641'; self.assertRaises(ValueError,build_command,self.values,self.root)
