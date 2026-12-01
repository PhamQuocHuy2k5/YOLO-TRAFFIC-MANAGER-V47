import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import install_demo_models as m
from tools import preflight_runtime as p


class InstallerSafetyTests(unittest.TestCase):
    def test_catalog_has_verified_sha_for_vietnam_plate_and_helmet(self):
        for key in ('helmet', 'plate'):
            self.assertEqual(len(m.CATALOG[key]['sha256']), 64)
            self.assertIn('huggingface', 'https://huggingface.co/' + m.CATALOG[key]['repo'])

    def test_missing_pretrained_checkpoint_is_never_simulated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(m, 'ROOT', root):
                self.assertFalse((root / 'models/helmet.pt').exists())
                with self.assertRaises(ValueError):
                    m.install_one('helmet', downloader=lambda **kw: root / 'missing.pt')

    def test_wrong_checksum_not_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bogus = root / 'bogus.pt'
            bogus.write_bytes(b'test'*30000)
            with patch.object(m, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'SHA-256 MISMATCH'):
                    m.install_one('plate', downloader=lambda **kw: bogus)
                self.assertFalse((root / 'models/vn_license_plate.pt').exists())

    def test_existing_model_not_replaced_or_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helmet = root / 'models/helmet.pt'
            helmet.parent.mkdir()
            helmet.write_bytes(b'existing')
            with patch.object(m, 'ROOT', root):
                r = m.install_one('helmet', downloader=lambda **kw: self.fail('network must not be called'))
                self.assertEqual(r['status'], 'kept_existing')
                self.assertEqual(helmet.read_bytes(), b'existing')

    def test_valid_sha_download_is_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / 'fake.pt'
            fake.write_bytes(b'legal-test-only-model'*15000)
            spec = dict(m.CATALOG['helmet'], sha256=hashlib.sha256(fake.read_bytes()).hexdigest())
            with patch.object(m, 'ROOT', root), patch.dict(m.CATALOG, {'helmet': spec}):
                r = m.install_one('helmet', downloader=lambda **kw: fake)
                self.assertEqual(r['status'], 'installed')
                self.assertEqual((root / 'models/helmet.pt').read_bytes(), fake.read_bytes())

    def test_probe_sql_not_requested_by_default(self):
        with patch('tools.audit_demo_release.report', return_value={'source_files': {'main.py': True}}):
            r = p.make_report(check_sql=False)
        self.assertEqual(r['sql_readonly_probe']['status'], 'not_requested')


if __name__ == '__main__':
    unittest.main()
