import unittest
from types import SimpleNamespace
import numpy as np
from app.phone_use import (associate_phone_riders, driver_review_candidates, classify_phone_observations,
                           rider_phone_flags, PhoneUseDetector)

class DenseReview(unittest.TestCase):
    def setUp(self):
        # Approximate box geometry manually transcribed from the supplied screenshot.
        # No real model predictions or accuracy measurements are implied.
        self.people={1:(342,227,548,595),2:(490,343,690,771),3:(710,417,922,810),4:(807,626,1040,840)}
        self.motos={1:(339,376,534,732),2:(500,515,691,837),3:(701,573,938,840),4:(628,227,713,306)}
    def test_foreground_occlusion_does_not_block_rider(self):
        pairs=associate_phone_riders(self.motos,self.people)
        self.assertEqual(set(pairs[3]),{3,4})
        self.assertEqual(driver_review_candidates(pairs,self.people,self.motos)[3],3)
    def test_phone_at_ear_linked_to_correct_person(self):
        raw=[dict(class_name='cell phone',xyxy=(841,470,857,495),confidence=.62)]
        obs=classify_phone_observations(raw,self.people,self.motos)
        flags=rider_phone_flags(obs,self.people,self.motos)
        self.assertEqual([(x['person_id'],x['type']) for x in flags],[(3,'suspected_use')])
    def test_head_gesture_with_other_hand_near_controls(self):
        k=[[0,0,0] for _ in range(17)]
        for i,v in {0:(828,471,.7),3:(845,477,.8),5:(780,517,.8),6:(850,522,.8),9:(738,602,.8),10:(851,486,.49)}.items(): k[i]=list(v)
        flags=rider_phone_flags([],self.people,self.motos,{3:k})
        self.assertEqual(flags[0]['type'],'suspected_one_hand')
        self.assertEqual(flags[0]['person_id'],3)
        k[10][2]=.12
        self.assertEqual(rider_phone_flags([],self.people,self.motos,{3:k}),[])
    def test_two_real_occupants_still_ambiguous(self):
        self.people[4]=(730,430,925,800)
        pairs=associate_phone_riders(self.motos,self.people)
        self.assertNotIn(3,driver_review_candidates(pairs,self.people,self.motos))
    def test_no_detection_no_phone_flag(self):
        self.assertEqual(rider_phone_flags([],self.people,self.motos,{}),[])
    def test_crop_budget_one_per_rider_first(self):
        d=PhoneUseDetector.__new__(PhoneUseDetector);d.conf=.5;d.imgsz=832;d.device='cpu';d.names={0:'USING_MOBILE'};d.object_model=None;d.pose_model=None
        calls=[]
        class Mock:
            def predict(self,im,**kw):
                calls.append(im.shape); return [SimpleNamespace(boxes=[])]
        d.model=Mock()
        d.predict(np.zeros((900,1200,3),np.uint8),self.people,self.motos,max_crops=3)
        self.assertEqual(d.last_diagnostics['crops'],3)
        self.assertEqual(d.last_diagnostics['scanned_riders'],3)
        self.assertEqual(d.last_diagnostics['driver_candidates'],3)
        self.assertEqual(d._crop_cursor,3)
    def test_low_score_without_pose_not_promoted(self):
        obs=classify_phone_observations([dict(class_name='cell_phone',xyxy=(841,470,857,495),confidence=.20)],self.people,self.motos)
        self.assertEqual(rider_phone_flags(obs,self.people,self.motos),[])
    def test_equal_vehicles_remain_unassigned(self):
        self.motos[9]=self.motos[3]
        self.assertNotIn(3,[pid for ids in associate_phone_riders(self.motos,self.people).values() for pid in ids])
    def test_wide_dedicated_box(self):
        p={1:(40,5,100,135)}; m={1:(36,98,112,170)}
        obs=classify_phone_observations([dict(class_name='USING_MOBILE',xyxy=(5,0,195,180),confidence=.65)],p,m)
        self.assertEqual(rider_phone_flags(obs,p,m)[0]['type'],'suspected_use')

if __name__=='__main__': unittest.main()
