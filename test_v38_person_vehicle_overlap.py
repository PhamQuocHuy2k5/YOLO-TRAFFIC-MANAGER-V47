"""Regression tests: person/vehicle are independent overlapping objects."""
import unittest
from app.detector import Detection, TrafficDetector

class PersonVehicleOverlapTests(unittest.TestCase):
    def test_rider_not_removed_by_motorcycle_box(self):
        bike = Detection((10, 10, 120, 180), 3, .95, "motorcycle")
        person = Detection((30, 20, 100, 155), 0, .82, "person")
        found = TrafficDetector._fuse_detections([bike, person], .5, .58, .84)
        self.assertEqual({d.eng_name for d in found}, {"motorcycle", "person"})
    def test_vehicle_conflict_still_deduplicated(self):
        car = Detection((10,10,120,180),2,.94,"car")
        truck = Detection((12,12,118,178),7,.72,"truck")
        found = TrafficDetector._fuse_detections([car,truck],.5,.58,.84)
        self.assertEqual([d.eng_name for d in found], ["car"])
    def test_same_class_duplicate_still_removed(self):
        a = Detection((10,10,120,180),3,.94,"motorcycle")
        b = Detection((12,12,118,178),3,.72,"motorcycle")
        found = TrafficDetector._fuse_detections([a,b],.5,.58,.84)
        self.assertEqual(len(found), 1)
    def test_rider_not_removed_during_final_filter(self):
        bike = Detection((10, 10, 120, 180), 3, .95, "motorcycle")
        person = Detection((30, 20, 100, 155), 0, .82, "person")
        settings={"min_box_area_ratio":0,"report_min_conf":0.1,"class_conf":{},"fusion_iou":.5,"conflict_iou":.58,"containment_iou":.84}
        found=TrafficDetector._filter_final_detections([bike, person], .35,settings, (720,1280))
        self.assertEqual(len(found), 2)

if __name__ == "__main__": unittest.main()
