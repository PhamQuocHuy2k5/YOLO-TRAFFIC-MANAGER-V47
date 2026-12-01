"""Read-only demo readiness report. Does not execute/download model checkpoints."""
from __future__ import annotations
import argparse
import configparser
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ('main.py', 'app/detector.py', 'app/anpr.py', 'app/phone_use.py',
            'app/violation_engine.py', 'app/gui.py', 'app/database.py', 'config.ini')
WEIGHTS = {'vehicle': 'yolo11s.pt', 'helmet': 'models/helmet.pt',
           'license_plate_local': 'models/vn_license_plate.pt',
           'license_plate_fallback': 'models/license_plate_detector.pt',
           'phone_use': 'models/phone_use.pt'}
PACKAGES = ('torch', 'ultralytics', 'easyocr', 'cv2', 'customtkinter', 'pyodbc')

def report():
    structure = {rel: (ROOT / rel).is_file() for rel in REQUIRED}
    weights = {}
    for name, rel in WEIGHTS.items():
        path = ROOT / rel
        weights[name] = {'present': path.is_file() and path.stat().st_size >= 100000,
                         'file': rel, 'size_bytes': path.stat().st_size if path.is_file() else 0}
    modules = {}
    for name in PACKAGES:
        try:
            modules[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, AttributeError):
            # Legacy tests inject a fake module without __spec__.
            modules[name] = name in __import__('sys').modules
    cuda = None
    if modules['torch']:
        try:
            import torch
            cuda = {'available': bool(torch.cuda.is_available()),
                    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    'torch_version': torch.__version__}
        except Exception as exc:
            cuda = {'error': str(exc)[:250]}
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / 'config.ini', encoding='utf-8')
    status = {'phone_use': cfg.getboolean('app', 'phone_use_enabled', fallback=False),
              'helmet': cfg.getboolean('app', 'violation_helmet_enabled', fallback=False),
              'anpr': cfg.getboolean('app', 'anpr_enabled', fallback=False)}
    return {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'project': ROOT.name,
        'source_files': structure,
        'weights': weights,
        'python_dependencies': modules,
        'cuda': cuda,
        'configured_enabled': status,
        'warnings': [
          'A present weight file is NOT proof of correct labels, successful loading or accuracy.',
          'No trained 3-class helmet / phone-use checkpoints are bundled in this release.',
          'Default ANPR detector may be downloaded at runtime if internet access is available.',
          'SQL connection, Windows GUI and inference accuracy must be tested on the target computer.',
          'No real-world detection accuracy is claimed without a labeled evaluation dataset.',
        ],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default='outputs/DEMO_READINESS.json')
    args = ap.parse_args()
    result = report()
    dest = Path(args.output)
    if not dest.is_absolute(): dest = ROOT / dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('--- DEMO READINESS (file exists, NOT model accuracy) ---')
    for name, item in result['weights'].items():
        print(('[FOUND]' if item['present'] else '[MISSING]'), name, item['file'])
    for name, ok in result['python_dependencies'].items():
        print(('[OK]' if ok else '[MISSING]'), 'Python:', name)
    print('CUDA:', result['cuda'])
    print('Details:', dest)
    if not all(result['source_files'].values()):
        print('[ERROR] Missing required project source files')
        return 2
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
