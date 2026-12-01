import unittest
from types import SimpleNamespace
import numpy as np
import cv2
from app.lane import RoadMarkingDetector
from app.phone_use import PhoneUseDetector

class DemoFixTests(unittest.TestCase):
    def test_non_paint_edges(self):
        img=np.full((480,640,3),65,np.uint8)
        cv2.line(img,(100,479),(260,250),(110,110,110),12)
        cv2.line(img,(540,479),(380,250),(110,110,110),12)
        cv2.rectangle(img,(130,335),(510,345),(110,110,110),-1)
        r=RoadMarkingDetector().detect(img)
        self.assertIsNone(r.left_line);self.assertIsNone(r.stop_line_y)
    def test_vehicle_paint_excluded(self):
        img=np.full((480,640,3),75,np.uint8)
        cv2.rectangle(img,(130,335),(510,345),(245,245,245),-1)
        self.assertIsNotNone(RoadMarkingDetector().detect(img).stop_line_y)
        self.assertIsNone(RoadMarkingDetector().detect(img,[(110,310,530,365)]).stop_line_y)
    def test_realistic_lane_geometry_synthetic(self):
        img=np.full((480,640,3),75,np.uint8)
        cv2.line(img,(100,479),(260,250),(245,245,245),12)
        cv2.line(img,(540,479),(380,250),(245,245,245),12)
        r=RoadMarkingDetector().detect(img)
        self.assertIsNotNone(r.left_line);self.assertIsNotNone(r.right_line)
    def test_crop_recovers_direct_class(self):
        d=PhoneUseDetector.__new__(PhoneUseDetector)
        d.conf=.50;d.imgsz=832;d.device='cpu';d.names={0:'USING_MOBILE'}
        class Mock:
            calls=0
            def predict(self,im,**kw):
                self.calls+=1
                if self.calls==1:return [SimpleNamespace(boxes=[])]
                box=SimpleNamespace(cls=np.array(0),conf=np.array(.73),xyxy=np.array([[52,40,130,170]]))
                return [SimpleNamespace(boxes=[box])]
        d.model=Mock()
        r=d.predict(np.zeros((200,200,3),np.uint8),{11:(40,5,100,135)},{21:(36,98,112,170)})
        self.assertEqual(r[0]['type'],'suspected_use');self.assertEqual(r[0]['person_id'],11)
        self.assertEqual(d.last_diagnostics['crops'],1)
    def test_no_prediction_no_flag(self):
        d=PhoneUseDetector.__new__(PhoneUseDetector)
        d.conf=.50;d.imgsz=832;d.device='cpu';d.names={0:'USING_MOBILE'}
        d.model=SimpleNamespace(predict=lambda *a,**kw:[SimpleNamespace(boxes=[])])
        self.assertEqual(d.predict(np.zeros((200,200,3),np.uint8),{11:(40,5,100,135)},{21:(36,98,112,170)}),[])
        self.assertEqual(d.last_diagnostics['crops'],2)
