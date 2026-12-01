import unittest
import cv2
import numpy as np
from app.lane import RoadMarkingDetector
from app.phone_use import classify_phone_observations, rider_phone_flags

class ReviewTests(unittest.TestCase):
    box=(270,240,370,342)
    def scene(self,mode):
        im=np.full((480,640,3),75,np.uint8)
        if mode!='blank': cv2.rectangle(im,(95,334),(545,345),(245,245,245),-1)
        cv2.rectangle(im,(270,240),(370,342),(65,65,65),-1)
        if mode=='partial': cv2.rectangle(im,(370,325),(550,350),(75,75,75),-1)
        return im
    def test_occluded_paint(self):
        im=self.scene('occluded'); d=RoadMarkingDetector();r=d.detect(im,[self.box]);self.assertEqual(len(r.occluded_markings),1);self.assertIsNone(r.stop_line_y)
        self.assertEqual(d.contact_candidates(r.occluded_markings,[self.box],im.shape),[self.box]);d.draw(im,r)
    def test_no_paint(self):
        self.assertFalse(RoadMarkingDetector().detect(self.scene('blank'),[self.box]).occluded_markings)
    def test_one_side_only(self):
        self.assertFalse(RoadMarkingDetector().detect(self.scene('partial'),[self.box]).occluded_markings)
    def test_not_vehicle_contact(self):
        im=self.scene('occluded'); d=RoadMarkingDetector();r=d.detect(im,[self.box]); self.assertFalse(d.contact_candidates(r.occluded_markings,[(270,240,370,290)],im.shape))
    def test_no_bridge_without_mask(self):
        self.assertFalse(RoadMarkingDetector().detect(self.scene('occluded')).occluded_markings)
    def flag(self,label,score,pose=None):
        p={11:(40,5,100,135)};m={21:(36,98,112,170)};box=(45,15,95,130) if label=='USING_MOBILE' else (60,40,70,55)
        obs=classify_phone_observations([dict(class_name=label,xyxy=box,confidence=score)],p,m)
        return rider_phone_flags(obs,p,m,{11:pose} if pose else {})[0]
    def test_dedicated_levels(self):
        for score,level in [(.3,'weak'),(.60,'review'),(.75,'strong')]: self.assertEqual(self.flag('USING_MOBILE',score)['review_level'],level)
    def test_phone_without_wrist_not_strong(self):
        self.assertEqual(self.flag('cell_phone',.90)['review_level'],'review')
    def test_phone_with_wrist_strong(self):
        pose=[[0,0,0] for _ in range(17)];pose[9]=[65,47,.8];pose[10]=[85,100,.8]
        self.assertEqual(self.flag('cell_phone',.70,pose)['review_level'],'strong')
if __name__=='__main__':unittest.main()
