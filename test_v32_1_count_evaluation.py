import unittest
from tools.evaluate_video_counts import evaluate_counts

class CountEvaluationTests(unittest.TestCase):
    def test_abs_error_by_class(self):
        report={'counts_by_class': {'Ô tô': {'count': 3}, 'Xe máy': {'count': 6}}}
        result=evaluate_counts(report,{'Ô tô':5,'Xe máy':5})
        self.assertEqual(result['class_count_mae'],1.5)
        self.assertEqual(result['total_absolute_error'],1)
    def test_missing_class_is_zero(self):
        result=evaluate_counts({'counts_by_class':{}},{'Xe máy':2})
        self.assertEqual(result['total_absolute_error'],2)
        self.assertEqual(result['class_count_mae'],2)

if __name__=='__main__': unittest.main()
