"""Smoke test ONLY installer-hash-verified checkpoints. Tests loading, not precision.

PyTorch checkpoints can contain executable Python; only explicitly accepted
models downloaded by tools.install_demo_models and whose hashes match their
installation receipt are loaded here. No arbitrary local .pt is executed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from tools.install_demo_models import ROOT, sha256_file


def run() -> dict:
    receipt = ROOT / 'outputs' / 'MODEL_INSTALL_MANIFEST.json'
    outcome = {'timestamp': datetime.now(timezone.utc).isoformat(), 'models': {}}
    if not receipt.exists():
        outcome['warning'] = 'No trusted installer manifest; no checkpoints executed.'
        return outcome
    installed = json.loads(receipt.read_text(encoding='utf-8'))
    from app.violation_engine import headwear_class_capabilities
    for model in installed.get('models', []):
        name = model.get('model', '<unknown>')
        # Only install records with source + SHA, and no local unknown candidates.
        if model.get('status') != 'installed' or not model.get('sha256') or not model.get('source'):
            outcome['models'][name] = {'status': 'skipped_unverified_or_existing'}
            continue
        path = ROOT / model['path']
        if not path.is_file() or sha256_file(path) != model['sha256']:
            outcome['models'][name] = {'status': 'hash_mismatch_or_missing'}
            continue
        try:
            import numpy as np
            from ultralytics import YOLO
            network = YOLO(str(path))
            names = network.names
            names_list = list(names.values()) if isinstance(names, dict) else list(names)
            inference = network.predict(np.zeros((320, 320, 3), dtype=np.uint8),
                                        conf=0.3, imgsz=320, device='cpu', verbose=False)
            result = {'status':'loaded_and_inferred_on_blank_image', 'names': [str(x) for x in names_list],
                      'test_only': 'Artificial blank frame; NOT an accuracy evaluation',
                      'result_count': len(inference[0].boxes) if inference and inference[0].boxes is not None else 0}
            if name == 'helmet':
                result['headwear_capabilities'] = headwear_class_capabilities(names)
            outcome['models'][name] = result
        except Exception as exc:
            outcome['models'][name] = {'status': 'load_or_inference_failed', 'error':str(exc)[:350]}
    return outcome


def main():
    output = ROOT / 'outputs' / 'MODEL_SMOKE.json'
    output.parent.mkdir(exist_ok=True, parents=True)
    try:
        data = run()
    except Exception as exc:
        data = {'fatal_error': str(exc)}
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    for k,v in data.get('models',{}).items():
        print(f"[{v['status']}] {k} {v.get('names','')}")
    print('Smoke report:', output)
    return 1 if data.get('fatal_error') or any(v['status'] in {'hash_mismatch_or_missing','load_or_inference_failed'}
                               for v in data.get('models',{}).values()) else 0


if __name__=='__main__':
    raise SystemExit(main())
