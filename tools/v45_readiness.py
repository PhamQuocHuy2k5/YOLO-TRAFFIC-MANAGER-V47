"""V45 model readiness; no arbitrary PyTorch checkpoint loaded by default."""
from __future__ import annotations
import argparse, json
from pathlib import Path

from app.config import ROOT_DIR, get_app_settings
from app.violation_engine import headwear_class_capabilities


def main():
    parser = argparse.ArgumentParser(description='Readiness for genuine V45 accuracy validation')
    parser.add_argument('--inspect-weights', action='store_true', help='Load YOUR trusted local helmet checkpoint for names audit')
    args = parser.parse_args()
    cfg = get_app_settings()
    paths = {
        'helmet': cfg.get('violation_helmet_model', 'models/helmet.pt'),
        'plate': cfg.get('anpr_local_model', 'models/vn_license_plate.pt'),
    }
    report = {'status': 'not_benchmarked', 'weights': {}, 'warnings': []}
    for key, value in paths.items():
        path = Path(value)
        if not path.is_absolute(): path = ROOT_DIR / path
        exists = path.is_file() and path.stat().st_size > 100_000
        report['weights'][key] = {'path': str(path), 'present': bool(exists)}
        if not exists:
            report['warnings'].append(f'{key}: required local model not found; inference accuracy unavailable')
    if args.inspect_weights and report['weights']['helmet']['present']:
        try:
            from ultralytics import YOLO
            # Ultralytics .pt weights may execute unsafe pickle on load.
            # Only inspect locally supplied checkpoints that you trust.
            m = YOLO(report['weights']['helmet']['path'])
            report['helmet_classes'] = headwear_class_capabilities(m.names)
            if not report['helmet_classes']['supports_three_way_labels']:
                report['warnings'].append('Helmet checkpoint is NOT three-class; replace/finetune before claiming sun-hat separation.')
        except Exception as exc:
            report['warnings'].append(f'helmet metadata inspection failed: {type(exc).__name__}: {exc}')
    else:
        report['warnings'].append('Helmet model class coverage not checked; use --inspect-weights with trusted local checkpoint.')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
