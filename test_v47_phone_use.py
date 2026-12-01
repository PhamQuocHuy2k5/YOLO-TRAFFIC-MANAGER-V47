import unittest
from app.phone_use import classify_phone_observations, normalize_label, PHONE_USE_CLASSES


class PhoneUseSafetyTests(unittest.TestCase):
    def setUp(self):
        self.people = {11: (40, 5, 100, 135)}
        self.motorcycles = {21: (36, 98, 112, 170)}

    def test_normalize_label(self):
        self.assertEqual(normalize_label('bike rider USING mobile'), 'bike_rider_using_mobile')
        self.assertIn('bike_rider_using_mobile', PHONE_USE_CLASSES)

    def test_direct_use_with_vehicle_association(self):
        raw = [{'class_name':'bike rider using mobile', 'xyxy':(46,17,93,113), 'confidence':0.85}]
        result = classify_phone_observations(raw, self.people, self.motorcycles)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['type'], 'suspected_use')
        self.assertEqual(result[0]['vehicle_id'], 21)

    def test_phone_object_never_asserts_use(self):
        raw = [{'class_name':'mobile phone','xyxy':(60,40,70,55),'confidence':0.90}]
        result = classify_phone_observations(raw,self.people,self.motorcycles)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['type'],'phone_visible')

    def test_pedestrian_not_flagged(self):
        raw = [{'class_name':'rider using phone','xyxy':(46,17,93,113),'confidence':.8}]
        self.assertEqual(classify_phone_observations(raw, self.people, {}), [])

    def test_duplicate_and_invalid(self):
        raw = [{'class_name':'phone_usage','xyxy':(46,17,93,113),'confidence':0.82}]*2 + [
            {'class_name':'phone_usage','xyxy':(20,20,20,50),'confidence':0.85}]
        result = classify_phone_observations(raw,self.people,self.motorcycles)
        self.assertEqual(len(result),1)

    def test_two_overlapping_vehicles_ambiguous(self):
        raw = [{'class_name':'phone_use','xyxy':(46,17,93,113),'confidence':.9}]
        self.assertEqual(classify_phone_observations(raw,self.people,{21:(36,98,112,170), 22:(36,98,112,170)}),[])

if __name__ == '__main__': unittest.main()
