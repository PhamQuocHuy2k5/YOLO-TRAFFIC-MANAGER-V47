import unittest
from app.recognition_summary import recognition_narrative, recognition_breakdown
class RecognitionSummaryTests(unittest.TestCase):
 def test_image_breakdown_vietnamese(self):
  counts={"Người":12,"Ô tô":15,"Xe máy":10,"Xe tải":4,"Xe buýt":2,"Xe đạp":1}
  text=recognition_narrative(counts)
  self.assertIn("44 đối tượng trong ảnh",text)
  self.assertIn("12 người",text)
  self.assertIn("32 phương tiện",text)
  self.assertIn("15 ô tô",text)
 def test_crossing_does_not_claim_unique(self):
  text=recognition_narrative({"car":3,"person":1},"video","line_crossing")
  self.assertIn("lượt qua vạch",text)
  self.assertIn("không phải số cá thể duy nhất",text)
 def test_tracks_and_fallback_are_distinct(self):
  self.assertIn("track ổn định",recognition_narrative({"Xe máy":2},"video","unique_tracks"))
  self.assertIn("ước lượng",recognition_narrative({"Xe máy":2},"video","max_concurrent_fallback"))
 def test_unknown_classes_remain_other(self):
  d=recognition_breakdown({"car":2,"abc":3,"person":4,"truck":-5})
  self.assertEqual((d['total'],d['vehicles'],d['people'],d['other']),(9,2,4,3))
 def test_empty_does_not_invent(self):
  self.assertIn("Không có",recognition_narrative({},"image"))
if __name__=='__main__':unittest.main()
