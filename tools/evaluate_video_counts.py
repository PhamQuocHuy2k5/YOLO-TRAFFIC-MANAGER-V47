"""Compare V31/V32 per-video JSON against manually verified counts.

Example:
  python tools/evaluate_video_counts.py outputs/video_thong_ke.json truth.csv

truth.csv: class_name,count (UTF-8 CSV); Vietnamese class names match software labels.
The tool evaluates *counts*, not object detection mAP/precision/recall.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def evaluate_counts(report, ground_truth):
    predicted = {str(name): int(info.get('count', 0)) for name, info in report['counts_by_class'].items()}
    classes = sorted(set(predicted) | set(ground_truth))
    rows = []
    for name in classes:
        actual, pred = int(ground_truth.get(name, 0)), predicted.get(name, 0)
        rows.append({'class_name': name, 'actual': actual, 'predicted': pred,
                     'absolute_error': abs(pred - actual),
                     'signed_error': pred-actual})
    mae = sum(row['absolute_error'] for row in rows) / len(rows) if rows else 0.
    return {'per_class': rows, 'class_count_mae': round(mae, 4),
            'total_actual': sum(ground_truth.values()), 'total_predicted': sum(predicted.values()),
            'total_absolute_error': abs(sum(ground_truth.values())-sum(predicted.values())),
            'disclaimer': 'Các chỉ số này đo sai số đếm theo lớp, không phải Precision/Recall/mAP.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_json', type=Path)
    parser.add_argument('ground_truth_csv', type=Path)
    parser.add_argument('--output', type=Path, default=None)
    args=parser.parse_args()
    report=json.loads(args.report_json.read_text(encoding='utf-8-sig'))
    with args.ground_truth_csv.open(encoding='utf-8-sig',newline='') as f:
        truth={row['class_name'].strip():int(row['count']) for row in csv.DictReader(f)}
    result=evaluate_counts(report,truth)
    path=args.output or args.report_json.with_name(args.report_json.stem+'_doi_chieu.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print('Saved:',path)

if __name__=='__main__':main()
