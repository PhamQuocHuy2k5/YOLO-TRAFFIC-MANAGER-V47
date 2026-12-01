import unittest
from app.phone_use import classify_phone_observations, rider_phone_flags
class CorroborationTests(unittest.TestCase):
    def flag(self, direct=None, phone=None, wrist=None):
        p={11:(40,5,100,135)}; m={21:(36,98,112,170)}; raw=[]
        if direct is not None: raw.append(dict(class_name='USING_MOBILE',xyxy=(45,15,95,130),confidence=direct))
        if phone is not None: raw.append(dict(class_name='cell_phone',xyxy=(60,40,70,55),confidence=phone))
        pose=[[0,0,0] for _ in range(17)]; pose[10]=[85,100,.8]
        if wrist is not None: pose[9]=wrist
        return rider_phone_flags(classify_phone_observations(raw,p,m),p,m,{11:pose})
    def test_weak_direct_does_not_override_wrist(self):
        x=self.flag(.35,.42,[65,47,.85])[0]; self.assertEqual(x['review_level'],'strong'); self.assertEqual(x['confidence'],.42); self.assertEqual(x['dedicated_confidence'],.35)
    def test_phone_wrist_without_direct(self):
        self.assertEqual(self.flag(None,.42,[65,47,.85])[0]['review_level'],'strong')
    def test_two_sources_with_wrist(self):
        self.assertEqual(self.flag(.35,.32,[65,47,.60])[0]['review_level'],'strong')
    def test_no_corroboration(self):
        self.assertEqual(self.flag(.35,.42)[0]['review_level'],'weak')
    def test_wrong_wrist_does_not_promote(self):
        self.assertEqual(self.flag(.35,.42,[90,100,.85])[0]['review_level'],'weak')
    def test_pose_uncertain_does_not_promote(self):
        self.assertEqual(self.flag(.35,.42,[65,47,.40])[0]['review_level'],'weak')
    def test_no_phone_no_flag(self):
        self.assertEqual(self.flag(None,None,[65,47,.85]),[])
if __name__=='__main__': unittest.main()
