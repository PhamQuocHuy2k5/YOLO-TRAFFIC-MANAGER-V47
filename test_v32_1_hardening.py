"""Regression tests for temporal evidence and SQL review-event persistence."""
import unittest
from app.violation_engine import HelmetEvidenceTracker, MotorcycleOccupancyTracker


class SafetyHardeningTests(unittest.TestCase):
    def test_helmet_requires_consecutive_samples(self):
        t = HelmetEvidenceTracker(min_hits=3)
        self.assertEqual(t.update(1,{10:'no_helmet'}),[])
        self.assertEqual(t.update(2,{10:'unknown'}),[])
        self.assertEqual(t.update(3,{10:'no_helmet'}),[])
        self.assertEqual(t.update(4,{10:'no_helmet'}),[])
        self.assertEqual(t.update(5,{10:'no_helmet'}),[10])
        self.assertEqual(t.update(6,{10:'no_helmet'}),[])

    def test_helmet_contradictory_observations_reset(self):
        t=HelmetEvidenceTracker(2)
        self.assertFalse(t.update(1,{2:'no_helmet'}))
        self.assertFalse(t.update(2,{2:'helmet'}))
        self.assertFalse(t.update(3,{2:'no_helmet'}))
        self.assertEqual(t.update(4,{2:'no_helmet'}),[2])

    def test_helmet_missing_track_resets_streak(self):
        t=HelmetEvidenceTracker(2)
        t.update(1,{2:'no_helmet'})
        t.update(2,{})
        self.assertFalse(t.update(3,{2:'no_helmet'}))
        self.assertEqual(t.update(4,{2:'no_helmet'}),[2])

    def test_helmet_sample_gap_resets_streak(self):
        t=HelmetEvidenceTracker(2)
        t.update(1,{2:'no_helmet'})
        self.assertFalse(t.update(4,{2:'no_helmet'}))

    def test_occupancy_frame_gap_resets_streak(self):
        t=MotorcycleOccupancyTracker(min_consecutive=3)
        motos={1:(100,150,200,220)}
        people={i:box for i,box in enumerate([(115,80,145,190),(150,85,175,195),(175,90,195,198)],1)}
        t.update(1,motos,people);t.update(2,motos,people)
        t.update(10,motos,people)
        self.assertFalse(t.events)
        t.update(11,motos,people);t.update(12,motos,people)
        self.assertEqual(len(t.events),1)

    def test_sql_review_table_and_bound_insert_present(self):
        # Source-contract check in Linux CI where SQL Server ODBC is absent.
        from pathlib import Path
        src=(Path(__file__).parent/'app'/'database.py').read_text(encoding='utf8')
        self.assertIn('CREATE TABLE dbo.violation_review_events',src)
        self.assertIn('suspected_events: list[dict[str, Any]]',src)
        self.assertIn('INSERT INTO dbo.violation_review_events',src)
        self.assertIn('conn.rollback()',src)

if __name__=='__main__': unittest.main()
