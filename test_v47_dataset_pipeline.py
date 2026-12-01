import tempfile
import unittest
from pathlib import Path
import yaml
from tools.prepare_training_data import prepare


class DatasetPipelineTests(unittest.TestCase):
    def create(self, root, classes):
        root.mkdir(parents=True,exist_ok=True)
        (root/'data.yaml').write_text(yaml.safe_dump({'names':classes}),encoding='utf8')
        for split in ('train','valid','test'):
            (root/split/'images').mkdir(parents=True)
            (root/split/'labels').mkdir(parents=True)

    def test_headwear_mapping_and_dedup_across_splits(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'src'; dest=Path(t)/'out'
            self.create(root,['rider','cap','helmet','no_helmet'])
            for split,raw in [('train',b'AA'),('valid',b'BB'),('test',b'AA')]:
                (root/split/'images'/'head.jpg').write_bytes(raw)
                (root/split/'labels'/'head.txt').write_text('1 0.5 0.5 0.3 0.3\n2 0.3 0.4 0.2 0.2\n',encoding='utf8')
            report=prepare(root,dest,'headwear')
            self.assertEqual(report['statistics']['train']['images'],1)
            self.assertEqual(report['statistics']['test']['images'],0)
            self.assertEqual(report['statistics']['train']['instances']['sun_hat'],1)
            self.assertEqual(report['statistics']['train']['instances']['helmet'],1)
            self.assertEqual(yaml.safe_load((dest/'data.yaml').read_text())['names'][2],'no_helmet')

    def test_phone_object_not_training_positive(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'src'; dest=Path(t)/'out'
            self.create(root,['mobile','rider using phone','rider without using phone'])
            (root/'train/images/a.jpg').write_bytes(b'abc')
            (root/'train/labels/a.txt').write_text('0 0.1 0.1 0.1 0.1\n1 0.5 0.5 0.5 0.5\n')
            report=prepare(root,dest,'phone')
            self.assertEqual(report['statistics']['train']['instances'],{'phone_use':1})
            label=next((dest/'labels/train').glob('*.txt')).read_text()
            self.assertEqual(len(label.splitlines()),1)

if __name__=='__main__':unittest.main()
