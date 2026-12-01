"""Regression for conservative rider association and helmet evidence."""
import unittest
from app.violation_engine import associate_riders, MotorcycleOccupancyTracker, aggregate_helmet_observations


class ConservativeReviewTests(unittest.TestCase):
    def setUp(self):
        self.motos={7:(100,150,200,220)}
        self.people={1:(115,80,145,190), 2:(150,85,175,195), 3:(175,90,195,198)}

    def test_pedestrian_outside_bike_anchor_ignored(self):
        people={4:(225,60,265,190)}
        self.assertEqual(associate_riders(self.motos,people),{})

    def test_three_stable_riders_trigger_one_review(self):
        t=MotorcycleOccupancyTracker(min_consecutive=3)
        for i in range(6):t.update(i,self.motos,self.people)
        self.assertEqual(len(t.events),1)
        self.assertEqual(t.events[0]['status'],'can_xac_minh')

    def test_rotating_person_tracks_do_not_trigger(self):
        t=MotorcycleOccupancyTracker(min_consecutive=3)
        for i in range(8):
            people={(pid+i*10):box for pid,box in self.people.items()}
            t.update(i,self.motos,people)
        self.assertFalse(t.events)

    def test_two_riders_one_without_helmet_is_suspect(self):
        linked={7:[1,2]}
        people={1:self.people[1],2:self.people[2]}
        detections=[
            {'type':'helmet','xyxy':(120,83,130,105),'confidence':0.91},
            {'type':'no_helmet','xyxy':(156,88,166,109),'confidence':0.88},
        ]
        status,confs=aggregate_helmet_observations(linked,people,detections)
        self.assertEqual(status,{7:'no_helmet'})
        self.assertAlmostEqual(confs[7],.88)

    def test_same_rider_conflicting_labels_are_unknown(self):
        linked={7:[1]}; people={1:self.people[1]}
        detections=[
            {'type':'helmet','xyxy':(120,83,130,105),'confidence':.9},
            {'type':'no_helmet','xyxy':(120,83,130,105),'confidence':.8},
        ]
        self.assertEqual(aggregate_helmet_observations(linked,people,detections)[0],{})

    def test_ambiguous_head_to_two_people_ignored(self):
        linked={7:[1,2]}
        people={1:(100,80,160,190),2:(120,80,180,190)}
        detections=[{'type':'no_helmet','xyxy':(132,90,142,103),'confidence':.9}]
        self.assertEqual(aggregate_helmet_observations(linked,people,detections)[0],{})

if __name__=='__main__':unittest.main()
