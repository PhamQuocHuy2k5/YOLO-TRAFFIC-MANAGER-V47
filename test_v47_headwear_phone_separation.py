import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import types
try:
    import ultralytics
except ImportError:
    ultralytics=types.ModuleType('ultralytics')
    ultralytics.YOLO=lambda *a,**k: None
    sys.modules['ultralytics']=ultralytics
from app.violation_engine import (OptionalHelmetDetector, resolve_helmet_heads,
    headwear_display_label, aggregate_helmet_observations)
from app.phone_use import classify_phone_observations, rider_phone_flags

class SeparateHeadwearPhone(unittest.TestCase):
    def setUp(self):
        self.people={11:(40,5,100,135)}
        self.motos={21:(36,98,112,170)}
        self.hat={'type':'helmet','xyxy':(50,5,90,32),'confidence':.88}
        self.pose=[[0,0,0] for _ in range(17)]
        self.pose[9]=[95,32,.9]; self.pose[10]=[80,104,.9]
    def flags(self,raw,pose=None,hat=True):
        return rider_phone_flags(classify_phone_observations(raw,self.people,self.motos),self.people,self.motos,
            {11:pose} if pose else {},headwear={11:self.hat} if hat else {})
    def raw(self,box,score=.9,label='cell_phone'):
        return dict(class_name=label,xyxy=box,confidence=score)
    def test_helmet_misclassified_as_phone_is_rejected(self):
        self.assertEqual(self.flags([self.raw((55,8,84,28))]),[])
    def test_direct_high_score_on_hat_is_rejected(self):
        self.assertEqual(self.flags([self.raw((55,8,84,28),.95,'USING_MOBILE')]),[])
    def test_dedicated_whole_rider_cannot_override_hat_conflict(self):
        self.assertEqual(self.flags([self.raw((55,8,84,28)),self.raw((43,9,98,134),.95,'USING_MOBILE')]),[])
    def test_actual_phone_next_to_ear_not_filtered(self):
        results=self.flags([self.raw((91,24,99,40),.80)],self.pose)
        self.assertEqual(results[0]['review_level'],'strong')
    def test_false_high_box_does_not_hide_real_phone(self):
        results=self.flags([self.raw((55,8,84,28),.98),self.raw((91,24,99,40),.70)],self.pose)
        self.assertEqual(results[0]['xyxy'],(91,24,99,40))
        self.assertEqual(results[0]['confidence'],.70)
    def test_crown_with_no_helmet_module_still_filtered(self):
        self.assertEqual(self.flags([self.raw((60,8,81,20))],hat=False),[])
    def test_direct_without_corroboration_not_strong(self):
        self.assertEqual(self.flags([self.raw((43,9,98,134),.95,'USING_MOBILE')])[0]['review_level'],'review')
    def test_low_direct_without_corroboration_is_not_warning(self):
        self.assertEqual(self.flags([self.raw((43,9,98,134),.35,'USING_MOBILE')]),[])
    def test_chest_phone_not_a_helmet(self):
        fake={'type':'helmet','xyxy':(54,59,72,77),'confidence':.95}
        self.assertEqual(resolve_helmet_heads(self.people,[fake]),{})
    def test_narrow_phone_near_face_not_a_helmet(self):
        fake={'type':'helmet','xyxy':(76,10,83,36),'confidence':.95}
        self.assertEqual(resolve_helmet_heads(self.people,[fake]),{})
    def test_both_wrists_on_controls_contradict_direct_only(self):
        self.pose[9]=[60,100,.9]
        self.assertEqual(self.flags([self.raw((43,9,98,134),.95,'USING_MOBILE')],self.pose),[])
    def test_missing_or_conflicting_headwear_is_unknown(self):
        self.assertEqual(resolve_helmet_heads(self.people,[]),{})
        self.assertEqual(resolve_helmet_heads(self.people,[self.hat,dict(self.hat,type='no_helmet')]),{})
    def negative(self,score):
        fake=SimpleNamespace(names={0:'helmet',1:'no_helmet'},predict=lambda *a,**k:[SimpleNamespace(boxes=[SimpleNamespace(cls=SimpleNamespace(item=lambda:1),xyxy=[SimpleNamespace(tolist=lambda:[50,5,90,32])],conf=SimpleNamespace(item=lambda:score))])])
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'helmet.pt';p.write_bytes(b'mock')
            with patch('ultralytics.YOLO',return_value=fake):
                detector=OptionalHelmetDetector(p,show_binary_helmet_candidate=True,show_binary_no_helmet_candidate=True)
            return detector._predict_crop(None)[0]
    def test_binary_negative_high_is_visible_but_not_violation(self):
        item=self.negative(.83)
        self.assertEqual(resolve_helmet_heads(self.people,[item])[11]['type'],'no_helmet')
        self.assertTrue(item['tentative'])
        self.assertEqual(headwear_display_label(item['type'],True)[0],'Nghi không đội nón')
        self.assertNotIn('no_helmet',aggregate_helmet_observations({21:[11]},self.people,[item])[0].values())
    def test_binary_negative_low_stays_unknown(self):
        self.assertEqual(self.negative(.65)['type'],'unknown')
    def test_sunhat_remains_co_mu(self):
        self.assertEqual(headwear_display_label('sun_hat')[0],'Có mũ - nón thường')
if __name__=='__main__':unittest.main()
