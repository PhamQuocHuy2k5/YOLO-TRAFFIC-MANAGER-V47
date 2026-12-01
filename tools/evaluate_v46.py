"""Ground-truth-only evaluation, no invented metrics or synthetic accuracy.

CSV columns (one row per annotated person/plate, not all mandatory):
 image_id,headwear_gt,headwear_pred,plate_gt,plate_pred,color_gt,color_pred
Blank ground truths mean not evaluated; 'unknown' predictions count as misses.
For multi-plate tests, repeat image_id for each physically visible annotated plate.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HEADWEAR_CLASSES = ('helmet', 'sun_hat', 'no_helmet')
COLOR_CLASSES = ('white', 'yellow', 'blue', 'red')
UNKNOWN = {'', 'unknown', 'khong_xac_dinh', 'none', 'null', 'n/a', '?'}


def norm(value: str) -> str:
    return (str(value or '').strip().lower()
            .replace(' ', '_').replace('-', '_'))


def normalize_plate(value: str) -> str:
    return ''.join(c for c in str(value or '').upper() if c.isascii() and c.isalnum())


def score_labels(rows: list[dict], task: str, classes: tuple[str, ...]) -> dict:
    actual_key, predicted_key = task + '_gt', task + '_pred'
    rows = [r for r in rows if norm(r.get(actual_key, '')) not in UNKNOWN]
    if not rows:
        return {'status': 'NO_GROUND_TRUTH', 'samples': 0}
    confusion: dict[str, dict[str, int]] = {k: {} for k in classes}
    gt_counts = Counter()
    predicted_counts = Counter()
    correct = 0
    unknown_count = 0
    for r in rows:
        gt = norm(r.get(actual_key, ''))
        pred = norm(r.get(predicted_key, ''))
        if gt not in classes:
            raise ValueError(f'Unexpected {task}_gt class: {gt}')
        pred = 'unknown' if pred in UNKNOWN or pred not in classes else pred
        correct += gt == pred
        gt_counts[gt] += 1
        predicted_counts[pred] += 1
        confusion[gt][pred] = confusion[gt].get(pred, 0) + 1
        unknown_count += pred == 'unknown'
    per_class = {}
    for c in classes:
        tp = confusion[c].get(c, 0)
        fp = predicted_counts.get(c, 0) - tp
        fn = gt_counts.get(c, 0) - tp
        p = tp/(tp+fp) if tp+fp else None
        recall = tp/(tp+fn) if tp+fn else None
        f1 = 2*p*recall/(p+recall) if p is not None and recall is not None and p+recall else 0.0
        per_class[c] = {'support': gt_counts[c], 'precision': p, 'recall': recall, 'f1': f1 if gt_counts[c] else None}
    supported = [x['f1'] for x in per_class.values() if x['support']]
    return {
        'status': 'MEASURED_ON_SUPPLIED_LABELS', 'samples': len(rows),
        'accuracy': correct/len(rows), 'unknown_prediction_rate': unknown_count/len(rows),
        'macro_f1_present_classes': sum(supported)/len(supported) if supported else None,
        'by_class': per_class, 'confusion': confusion,
        'scope_warning': 'This is classification accuracy on provided labels, NOT detection mAP.',
    }


def score_ocr(rows: list[dict]) -> dict:
    rows = [r for r in rows if normalize_plate(r.get('plate_gt'))]
    if not rows:
        return {'status': 'NO_GROUND_TRUTH', 'plates': 0}
    correct = sum(normalize_plate(r.get('plate_gt')) == normalize_plate(r.get('plate_pred')) for r in rows)
    by_image: dict[str, list[bool]] = defaultdict(list)
    for i, r in enumerate(rows):
        img = str(r.get('image_id') or f'row_{i}')
        by_image[img].append(normalize_plate(r.get('plate_gt')) == normalize_plate(r.get('plate_pred')))
    multi = {img: v for img, v in by_image.items() if len(v) >= 2}
    return {
        'status':'MEASURED_ON_SUPPLIED_LABELS', 'plates':len(rows),
        'exact_string_match':correct/len(rows),
        'images_with_2plus_visible_plates':len(multi),
        'multi_plate_exact_match_all': (sum(all(v) for v in multi.values())/len(multi) if multi else None),
        'multi_plate_per_plate_recall': (sum(sum(v) for v in multi.values())/sum(map(len,multi.values())) if multi else None),
        'scope_warning':'Counts correspond to annotated visible plates; no detection mAP is calculated.',
    }


def evaluate(rows: list[dict]) -> dict:
    return {
        'data_rows': len(rows),
        'headwear': score_labels(rows, 'headwear', HEADWEAR_CLASSES),
        'plate_color': score_labels(rows, 'color', COLOR_CLASSES),
        'ocr': score_ocr(rows),
        'evidence': 'Ground truth entered by operator; verify independence and camera-based train/test split.',
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate labeled V46 results; never fabricate AI accuracy.')
    parser.add_argument('csv_file', help='A UTF-8 CSV with real ground truth and predictions.')
    parser.add_argument('--output', default='results/v46_accuracy_report.json')
    args=parser.parse_args()
    with open(args.csv_file, encoding='utf-8-sig', newline='') as f:
        data = list(csv.DictReader(f))
    report = evaluate(data)
    output=Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('Saved:', output)


if __name__ == '__main__':
    main()
