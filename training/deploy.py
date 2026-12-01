"""Safely install validated local weights; never overwrites the prior weights without backup."""
from pathlib import Path
import argparse
import shutil
from datetime import datetime


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=['vehicle', 'plate', 'headwear'])
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--confirmed-evaluated', action='store_true', help='I compared test set metrics and verified labels and model class names')
    a = p.parse_args()
    if not a.confirmed_evaluated:
        p.error('Deployment blocked: evaluate test set and pass --confirmed-evaluated')
    src = a.weights.resolve()
    if not src.is_file() or src.suffix.lower() != '.pt':
        p.error('File .pt not found')
    root = Path(__file__).resolve().parent.parent
    if a.task == 'headwear':
        # Validate the actual model metadata before replacing live safety labels.
        try:
            from ultralytics import YOLO
            model = YOLO(str(src))
            names = {str(v).lower().replace('-', '_').replace(' ', '_') for v in model.names.values()}
        except Exception as exc:
            p.error(f'Cannot load headwear weights: {exc}')
        if not {'helmet', 'no_helmet', 'sun_hat'} <= names:
            p.error(f'Headwear model needs explicit helmet, no_helmet and sun_hat labels; got {names}')
        dest = root / 'models' / 'helmet.pt'
    elif a.task == 'vehicle':
        from configparser import ConfigParser
        cfg_path = root / 'config.ini'
        cfg = ConfigParser(interpolation=None)
        cfg.read(cfg_path, encoding='utf-8')
        dest = root / 'models' / 'vehicle_finetuned.pt'
    elif a.task == 'plate':
        dest = root / 'models' / 'vn_license_plate.pt'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src == dest.resolve():
        p.error('Source and destination are the same file')
    if dest.exists():
        backup = dest.with_name(dest.stem + '.backup_' + datetime.now().strftime('%Y%m%d_%H%M%S') + dest.suffix)
        shutil.copy2(dest, backup)
        print('Backup:', backup)
    shutil.copy2(src, dest)
    if a.task == 'vehicle':
        cfg.set('app', 'model', 'models/vehicle_finetuned.pt')
        with cfg_path.open('w', encoding='utf-8') as f:
            cfg.write(f)
    print('Installed:', dest)
    print('Restart app and verify using real images/video. Roll back to original weights if worse.')


if __name__ == '__main__':
    main()
