"""Model-agnostic regression tests for honest on-screen labels and phone model catalog."""
import unittest
from app.violation_engine import headwear_display_label
from app.phone_use import normalize_label, PHONE_USE_CLASSES, classify_phone_observations
from tools.install_demo_models import CATALOG

class FinalHeadwearPhoneDemo(unittest.TestCase):
    def test_binary_positive_shows_co_mu_not_nghi(self):
        for is_tentative in (True, False):
            self.assertEqual(headwear_display_label('helmet', is_tentative)[0], 'Có mũ - chưa rõ loại' if is_tentative else 'Có mũ - bảo hiểm')
    def test_sunhat_shows_co_mu(self):
        self.assertEqual(headwear_display_label('sun_hat')[0], 'Có mũ - nón thường')
    def test_no_helmet_not_concluded_from_negative_binary_model(self):
        self.assertEqual(headwear_display_label('no_helmet')[0], 'Không đội nón')
    def test_unknown_not_co_mu(self):
        self.assertEqual(headwear_display_label('unknown')[0], 'Chưa rõ đội nón')
    def test_published_phone_class_is_recognized(self):
        self.assertEqual(normalize_label('USING_MOBILE'), 'using_mobile')
        self.assertIn('using_mobile', PHONE_USE_CLASSES)
        result = classify_phone_observations(
            [{'class_name':'USING_MOBILE','xyxy':(46,17,93,113),'confidence':.9}],
            {11: (40,5,100,135)}, {21:(36,98,112,170)})
        self.assertEqual(result[0]['type'], 'suspected_use')
    def test_phone_source_is_pinned_and_not_claimed_licensed(self):
        self.assertEqual(CATALOG['phone']['target'], 'models/phone_use.pt')
        self.assertEqual(len(CATALOG['phone']['sha256']), 64)
        self.assertIn('NOT DECLARED', CATALOG['phone']['license'])

if __name__ == '__main__':
    unittest.main()
