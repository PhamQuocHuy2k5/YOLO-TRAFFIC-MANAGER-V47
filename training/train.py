"""Train/evaluate YOLO detectors for YOLO Traffic Manager. Requires labeled images."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VEHICLE_NAMES = {'car', 'motorcycle', 'bus', 'truck'}
HEADWEAR_NAMES = {'helmet', 'no_helmet', 'sun_hat'}
PHONE_NAMES = {'phone_use'}


def load_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit('Missing PyYAML. Run: python -m pip install pyyaml') from exc
    with path.open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def inspect_dataset(yaml_path: Path, task: str, require_test=False):
    if not yaml_path.is_file():
        raise ValueError(f'Dataset YAML not found: {yaml_path}')
    config = load_yaml(yaml_path)
    if not isinstance(config, dict):
        raise ValueError('dataset YAML must be a mapping')
    names = config.get('names')
    if isinstance(names, dict):
        names = [str(names[i] if i in names else names[str(i)]) for i in range(len(names))]
    if not isinstance(names, list) or not names:
        raise ValueError('dataset YAML must contain ordered class names')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate class names')
    if task == 'vehicle' and not VEHICLE_NAMES.issubset(set(names)):
        raise ValueError('Vehicle dataset must include exactly-named classes car, motorcycle, bus, truck (others optional). App depends on these names.')
    if task == 'headwear' and not HEADWEAR_NAMES.issubset(set(names)):
        raise ValueError('Headwear dataset requires helmet, no_helmet, sun_hat as distinct classes.')
    if task == 'phone' and names != ['phone_use']:
        raise ValueError('Phone-use detector must have exactly one class: phone_use (NOT generic phone).')
    if task == 'sign' and (len(names)<2 or any(not str(n).strip() for n in names)):
        raise ValueError('Sign dataset must have >=2 distinct nonempty classes, e.g. P-102, W-224')
    if task == 'plate' and len(names) != 1:
        raise ValueError('Plate detector needs one bounding-box class (e.g. license_plate); characters are trained separately.')
    root = Path(config.get('path') or yaml_path.parent)
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    split_paths = {}
    image_hashes = {}
    stats = {}
    errors = []
    for split in ('train', 'val', 'test'):
        folder = config.get(split)
        if folder is None:
            if split != 'test' or require_test:
                errors.append(f'Missing required {split} split')
            continue
        if isinstance(folder, list):
            errors.append(f'{split}: use a single image directory for audit')
            continue
        image_dir = Path(folder)
        if not image_dir.is_absolute():
            image_dir = root / image_dir
        image_dir = image_dir.resolve()
        if not image_dir.is_dir():
            errors.append(f'{split}: image directory does not exist: {image_dir}')
            continue
        images = sorted(p for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not images:
            errors.append(f'{split}: no images')
        counts = Counter()
        missing = 0
        for img in images:
            # YOLO images/... -> labels/... (keep relative subfolders)
            parts = list(img.parts)
            hits = [i for i, s in enumerate(parts) if s == 'images']
            if not hits:
                errors.append(f'Expected images/ path for {img}')
                continue
            parts[hits[-1]] = 'labels'
            label = Path(*parts).with_suffix('.txt')
            if not label.exists():
                missing += 1  # negative examples are valid
            else:
                for line_num, raw in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
                    fields = raw.split()
                    try:
                        if len(fields) != 5:
                            raise ValueError('Expected 5 columns')
                        cls_number = int(fields[0])
                        floats = [float(x) for x in fields[1:]]
                        if not (0 <= cls_number < len(names)) or not all(0 <= x <= 1 for x in floats) or floats[2] <= 0 or floats[3] <= 0:
                            raise ValueError('Invalid class/box range')
                        counts[names[cls_number]] += 1
                    except ValueError as exc:
                        errors.append(f'Bad label {label}:{line_num}: {exc}')
            # Hash entire file, ensures identical images aren't split into train/val/test.
            digest = hashlib.sha256(img.read_bytes()).hexdigest()
            if digest in image_hashes and image_hashes[digest][0] != split:
                errors.append(f'Data leak: identical image in {image_hashes[digest][0]} and {split}: {img}')
            image_hashes.setdefault(digest, (split, str(img)))
        split_paths[split] = str(image_dir)
        stats[split] = {'images': len(images), 'unlabeled_images': missing, 'class_instances': dict(counts)}
    report = {'yaml': str(yaml_path), 'task': task, 'classes': names, 'statistics': stats, 'errors': errors[:100], 'error_count': len(errors)}
    return report


def main():
    parser = argparse.ArgumentParser(description='Audit, train and evaluate YOLO traffic models')
    parser.add_argument('action', choices=['audit', 'train', 'val'])
    parser.add_argument('--task', choices=['vehicle', 'plate', 'headwear', 'phone', 'sign'], required=True)
    parser.add_argument('--data', type=Path, required=True, help='dataset.yaml path')
    parser.add_argument('--weights', default=None, help='pretrained or local .pt file')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default=None, help='cpu or 0 for first NVIDIA GPU')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--name', default=None)
    args = parser.parse_args()
    data = args.data.expanduser().resolve()
    report = inspect_dataset(data, args.task, require_test=args.action == 'val')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report['error_count']:
        raise SystemExit('Dataset audit FAILED. Fix errors before training.')
    if args.action == 'audit':
        print('Dataset audit OK; check class distribution and label quality manually before training.')
        return
    if args.epochs <= 0 or args.imgsz < 320 or args.batch == 0:
        raise SystemExit('Invalid training settings')
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit('Install requirements first: python -m pip install -r requirements.txt') from exc
    weights = args.weights or ('yolo11s.pt' if args.task in {'vehicle', 'headwear', 'sign'} else 'yolo11n.pt')
    model = YOLO(weights)
    if args.action == 'train':
        run_args = dict(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                        workers=args.workers, patience=25, seed=42, project=str(Path('training/runs').resolve()),
                        name=args.name or args.task, exist_ok=False, plots=True, save=True)
        if args.device is not None:
            run_args['device'] = int(args.device) if args.device.isdigit() else args.device
        model.train(**run_args)
        print('Training finished. Evaluate the best.pt on a separate test split before deployment.')
    else:
        if not args.weights or not Path(args.weights).is_file():
            raise SystemExit('Validation requires --weights PATH_TO_BEST_PT')
        kwargs = dict(data=str(data), split='test', imgsz=args.imgsz, plots=True)
        if args.device is not None:
            kwargs['device'] = int(args.device) if args.device.isdigit() else args.device
        metrics = model.val(**kwargs)
        print('Test metrics:', metrics.results_dict)
        print('Report per-class precision/recall; for plates also separately measure OCR whole-plate exact match.')


if __name__ == '__main__':
    main()
