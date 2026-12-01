import unittest,tempfile,json
from pathlib import Path
from benchmark.run import metrics,load_coco,canon

class BenchmarkTest(unittest.TestCase):
    def test_perfect(self):
        g=[(1,'car',[0,0,10,10])]; p=[(1,'car',[0,0,10,10],.9)]
        r=metrics(g,p,['car']);self.assertAlmostEqual(r['map50_95'],1);self.assertEqual(r['f1'],1)
    def test_empty_predictions(self):
        r=metrics([(1,'car',[0,0,10,10])],[],['car']);self.assertEqual(r['map50'],0);self.assertEqual(r['fn'],1)
    def test_duplicate_and_negative(self):
        g=[(1,'car',[0,0,10,10])];p=[(1,'car',[0,0,10,10],.9),(1,'car',[0,0,10,10],.8),(2,'car',[0,0,10,10],.7)]
        r=metrics(g,p,['car']);self.assertEqual((r['tp'],r['fp'],r['fn']),(1,2,0));self.assertAlmostEqual(r['precision'],1/3)
    def test_iou_thresholds(self):
        r=metrics([(1,'car',[0,0,10,10])],[(1,'car',[0,0,6,10],.9)],['car']);self.assertEqual(r['map50'],1);self.assertAlmostEqual(r['map50_95'],.3)
    def test_wrong_class_and_conf(self):
        g=[(1,'car',[0,0,10,10]),(1,'truck',[20,20,30,30])];p=[(1,'truck',[0,0,10,10],.9),(1,'truck',[20,20,30,30],.2)]
        r=metrics(g,p,['car','truck']);self.assertEqual((r['tp'],r['fp'],r['fn']),(0,1,2));self.assertAlmostEqual(r['map50'],.25)
    def test_mapping_and_negatives(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'a.jpg').touch();(p/'b.jpg').touch(); a=p/'ann.json'; data={'images':[{'id':1,'width':100,'height':100,'file_name':'a.jpg'},{'id':2,'width':100,'height':100,'file_name':'b.jpg'}],'categories':[{'id':6,'name':'motorbike'}],'annotations':[{'id':1,'image_id':1,'category_id':6,'bbox':[1,1,10,10]}]};a.write_text(json.dumps(data));imgs,gt,counts,cats=load_coco(a,p,['motorcycle']);self.assertEqual(len(imgs),2);self.assertEqual(counts,{'motorcycle':1});data['annotations'][0]['iscrowd']=1;a.write_text(json.dumps(data));self.assertRaises(ValueError,load_coco,a,p,['motorcycle'])
    def test_alias(self):self.assertEqual(canon('no_helmet'),'no helmet')
