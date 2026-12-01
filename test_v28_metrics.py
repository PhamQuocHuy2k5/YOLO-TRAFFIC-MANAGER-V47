import unittest
from tools.evaluate_detections import evaluate
class MetricsTest(unittest.TestCase):
    def test_one_correct_one_false_and_one_missed(self):
        gt=[{'image_id':'a','class':'car','box':[0,0,10,10]}, {'image_id':'b','class':'car','box':[0,0,10,10]}]
        pred=[{'image_id':'a','class':'car','box':[0,0,10,10],'confidence':.9},
              {'image_id':'a','class':'car','box':[20,20,30,30],'confidence':.8}]
        c=evaluate(gt,pred)['classes']['car'];self.assertEqual((c['tp'],c['fp'],c['fn']),(1,1,1))
        self.assertAlmostEqual(c['f1'],.5)
    def test_zero_annotations_no_fabricated_metric(self):
        self.assertEqual(evaluate([],[])['classes'],{})
if __name__=='__main__': unittest.main()
