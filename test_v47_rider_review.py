import unittest
from types import SimpleNamespace
import numpy as np
from app.phone_use import PhoneUseDetector, classify_phone_observations, rider_phone_flags

class RiderReview(unittest.TestCase):
    def setUp(self):
        self.p={11:(40,5,100,135)}; self.m={21:(36,98,112,170)}
        self.raw=[dict(class_name='cell phone',xyxy=(60,40,70,55),confidence=.90)]
    def observations(self, raw=None):
        return classify_phone_observations(self.raw if raw is None else raw,self.p,self.m)
    def test_phone_upper_body(self):
        r=rider_phone_flags(self.observations(),self.p,self.m)
        self.assertEqual(r[0]['type'],'suspected_use')
        self.assertEqual(r[0]['evidence'],'phone_near_upper_body')
    def test_phone_at_waist_not_flagged(self):
        obs=self.observations([dict(class_name='cell phone',xyxy=(60,110,70,120),confidence=.90)])
        self.assertEqual(rider_phone_flags(obs,self.p,self.m),[])
    def pose(self):
        k=[[0,0,0] for _ in range(17)]
        k[5]=[55,40,.9];k[6]=[85,40,.9]
        k[9]=[70,100,.9];k[10]=[68,45,.9]
        return k
    def test_one_hand_visible(self):
        self.assertEqual(rider_phone_flags([],self.p,self.m,{11:self.pose()})[0]['type'],'suspected_one_hand')
    def test_occluded_not_one_hand(self):
        k=self.pose();k[10][2]=.1
        self.assertEqual(rider_phone_flags([],self.p,self.m,{11:k}),[])
    def test_two_hands_near_controls_not_flagged(self):
        k=self.pose();k[10]=[80,100,.9]
        self.assertEqual(rider_phone_flags([],self.p,self.m,{11:k}),[])
    def test_two_riders_no_assignment(self):
        self.p[12]=(41,5,101,135)
        self.assertEqual(rider_phone_flags(self.observations(),self.p,self.m,{11:self.pose()}),[])
    def test_phone_far_from_visible_wrists(self):
        k=self.pose();k[10]=[90,100,.9]
        self.assertEqual(rider_phone_flags(self.observations(),self.p,self.m,{11:k}),[])
    def test_coco_fallback_without_special_model(self):
        d=PhoneUseDetector.__new__(PhoneUseDetector); d.model=None; d.conf=.5;d.imgsz=832;d.device='cpu';d.object_ids=[67];d.pose_model=None
        box=SimpleNamespace(xyxy=np.array([[32,40,42,55]]),conf=np.array(.8))
        d.object_model=SimpleNamespace(predict=lambda *a,**kw:[SimpleNamespace(boxes=[box])])
        self.assertEqual(d.predict(np.zeros((200,200,3),np.uint8),self.p,self.m)[0]['type'],'suspected_use')
