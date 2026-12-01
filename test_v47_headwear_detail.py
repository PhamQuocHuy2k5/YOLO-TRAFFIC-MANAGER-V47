import unittest
import numpy as np
from types import SimpleNamespace as NS
from app.violation_engine import resolve_helmet_heads, OptionalHelmetDetector, headwear_display_label
from app.phone_use import classify_phone_observations, rider_phone_flags, PhoneUseDetector

class DetailTests(unittest.TestCase):
    def setUp(self):
        self.p={11:(40,5,100,135)};self.m={21:(36,98,112,170)}
        self.hat=dict(type='helmet',xyxy=(50,5,90,32),confidence=.88)
        self.pose=[[0,0,0] for _ in range(17)];self.pose[9]=[88,24,.9];self.pose[10]=[80,104,.9]
    def low(self,view,score=.62,box=(50,5,90,32)):
        return dict(type='unknown',candidate_type='no_helmet',view=view,xyxy=box,confidence=score)
    def test_two_views_recover_negative(self):
        item=resolve_helmet_heads(self.p,[self.low('scene'),self.low('head:11',.64)])[11]
        self.assertEqual(item['type'],'no_helmet');self.assertTrue(item['tentative']);self.assertEqual(item['confidence'],.64)
    def test_same_view_not_corroboration(self):
        self.assertEqual(resolve_helmet_heads(self.p,[self.low('scene'),self.low('scene')]),{})
    def test_low_negative_no_override_positive(self):
        self.assertEqual(resolve_helmet_heads(self.p,[self.hat,self.low('scene'),self.low('head')])[11]['type'],'helmet')
    def test_conflicting_firm_states_unknown(self):
        self.assertEqual(resolve_helmet_heads(self.p,[self.hat,dict(self.hat,type='no_helmet')]),{})
    def test_label_capabilities(self):
        self.assertEqual(headwear_display_label('helmet',True)[1],'Có mũ - chưa rõ loại')
        self.assertEqual(headwear_display_label('helmet',False)[1],'Mũ bảo hiểm')
        self.assertEqual(headwear_display_label('sun_hat')[1],'Nón thường/che nắng')
        self.assertEqual(headwear_display_label('no_helmet',True)[1],'Nghi không đội nón')
        self.assertEqual(headwear_display_label('unknown')[1],'Không xác định')
    def test_head_roi_and_contrast_retry(self):
        d=OptionalHelmetDetector.__new__(OptionalHelmetDetector);d.conf=.45;d.image_size=832
        calls=[]
        def fake(frame,offset=(0,0),size=None,**kw):
            calls.append(kw.get('view','scene'));return []
        d._predict_crop=fake
        d.predict(np.zeros((180,180,3),np.uint8),self.p,max_rois=2)
        self.assertEqual(calls,['scene','head:11','contrast:11'])
    def flags(self,raw,pose=None,hat=True):
        return rider_phone_flags(classify_phone_observations(raw,self.p,self.m),self.p,self.m,{11:pose} if pose else {},headwear={11:self.hat} if hat else {})
    def test_phone_edge_of_hat_with_wrist(self):
        x=self.flags([dict(class_name='cell_phone',xyxy=(83,17,92,32),confidence=.48)],self.pose)[0]
        self.assertEqual(x['review_level'],'strong');self.assertEqual(x['confidence'],.48)
    def test_hat_center_not_phone(self):
        self.pose[9]=[70,20,.9]
        self.assertEqual(self.flags([dict(class_name='cell_phone',xyxy=(55,8,84,28),confidence=.95)],self.pose),[])
    def test_edge_of_hat_without_wrist_rejected(self):
        self.assertEqual(self.flags([dict(class_name='cell_phone',xyxy=(83,17,92,32),confidence=.9)]),[])
    def test_best_evidence_over_confidence(self):
        raw=[dict(class_name='cell_phone',xyxy=(72,65,78,77),confidence=.92),dict(class_name='cell_phone',xyxy=(83,17,92,32),confidence=.48)]
        x=self.flags(raw,self.pose)[0];self.assertEqual(x['confidence'],.48)
    def test_wrist_retry_real_crop_coordinates(self):
        d=PhoneUseDetector.__new__(PhoneUseDetector);d.conf=.5;d.imgsz=832;d.device='cpu';d.model=None;d.object_ids=[67]
        calls=[]
        class ObjectModel:
            def predict(self,im,**kw):
                calls.append(kw['conf']);return [NS(boxes=[])]
        class PoseModel:
            def predict(self,im,**kw):
                # person crop begins at (28,0) for this fixture.
                k=np.zeros((1,17,3));k[0,9]=[60,24,.9];k[0,10]=[52,104,.9];k[0,5]=[25,35,.9];k[0,6]=[60,35,.9]
                return [NS(boxes=NS(xyxy=np.array([[12,5,72,135]])),keypoints=NS(data=k))]
        d.object_model=ObjectModel();d.pose_model=PoseModel()
        d.predict(np.zeros((180,180,3),np.uint8),self.p,self.m,max_crops=2)
        self.assertEqual(d.last_diagnostics['wrist_crops'],2);self.assertEqual(calls,[.18,.18,.15,.15])

if __name__=='__main__':unittest.main()
