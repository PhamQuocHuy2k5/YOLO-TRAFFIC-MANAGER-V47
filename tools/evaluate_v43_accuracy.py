"""Evaluate explicitly labeled V43 predictions. Never invent AI accuracy.

CSV columns: image_id,task,gt,pred. Tasks: headwear, plate_color, plate_text.
Each row is a matched ground-truth instance; an empty prediction is a miss.
For false positive OCR detections, provide gt empty and pred populated.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = {
    'headwear': ('helmet', 'no_helmet', 'sun_hat', 'unknown'),
    'plate_color': ('Trắng', 'Vàng', 'Xanh', 'Đỏ', 'Không xác định'),
}


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j-1] + 1, previous[j-1] + (ca != cb)))
        previous = current
    return previous[-1]


def normalize_text(t: str) -> str:
    return ''.join(ch for ch in str(t or '').upper() if ch.isascii() and ch.isalnum())


def evaluate(rows: list[dict]) -> dict:
    report = {}
    for task in ('headwear', 'plate_color', 'plate_text'):
        sample = [row for row in rows if row.get('task', '').strip() == task]
        if not sample:
            report[task] = {'n': 0, 'status': 'not_evaluated'}
            continue
        if task != 'plate_text':
            classes = CLASSES[task]
            counts = Counter((r.get('gt','').strip(),r.get('pred','').strip()) for r in sample)
            labels = set(classes) | {x for pair in counts for x in pair}
            per_class = {}
            for name in sorted(labels):
                if not name: continue
                tp = counts[(name, name)]
                fp = sum(n for (gt,pred),n in counts.items() if pred == name and gt != name)
                fn = sum(n for (gt,pred),n in counts.items() if gt == name and pred != name)
                # If class not represented in GT, avoid giving false perfect score.
                n_true = tp + fn
                if not n_true:
                    continue
                precision = tp/(tp+fp) if tp+fp else 0.0
                recall = tp/n_true
                per_class[name] = {'support': n_true, 'precision': round(precision,4),
                                   'recall': round(recall,4),
                                   'f1': round(2*precision*recall/(precision+recall),4) if precision+recall else 0.0}
            report[task] = {
                'n': len(sample),
                'accuracy': round(sum(n for (gt,pred),n in counts.items() if gt==pred)/len(sample),4),
                'macro_f1': round(sum(x['f1'] for x in per_class.values())/len(per_class),4) if per_class else None,
                'per_class': per_class,
                'confusion': [{'gt':a,'pred':b,'count':n} for (a,b),n in sorted(counts.items())],
            }
        else:
            total_gt=correct=missed=extra=edit_total=char_total=0
            by_image: dict[str,list[bool]] = defaultdict(list)
            for row in sample:
                gt=normalize_text(row.get('gt',''))
                pred=normalize_text(row.get('pred',''))
                if not gt:
                    extra += int(bool(pred))
                    continue
                total_gt += 1
                matched = gt == pred
                correct += int(matched)
                missed += int(not bool(pred))
                edit_total += edit_distance(gt,pred)
                char_total += len(gt)
                by_image[row.get('image_id','')].append(matched)
            multi_images = [flags for flags in by_image.values() if len(flags) >= 2]
            report[task] = {
                'n': len(sample),'plates_with_gt': total_gt,
                'exact_match_rate': round(correct/total_gt,4) if total_gt else None,
                'cer': round(edit_total/char_total,4) if char_total else None,
                'missed_plate_text': missed, 'extra_predicted_plates': extra,
                'multi_plate_images': len(multi_images),
                'multi_plate_all_correct': sum(all(x) for x in multi_images),
                'multi_plate_all_correct_rate': round(sum(all(x) for x in multi_images)/len(multi_images),4) if multi_images else None,
                'note': 'Measures OCR matched against labels, not plate detection mAP.',
            }
    return {'evaluation_rows': len(rows), 'metrics': report}


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument('--csv',type=Path,required=True,help='Manually verified ground truth and V43 predictions')
    p.add_argument('--out',type=Path,default=Path('results/v43_evaluation.json'))
    args=p.parse_args()
    if not args.csv.is_file(): p.error(f'Missing annotated CSV: {args.csv}')
    with args.csv.open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'image_id','task','gt','pred'}.issubset(reader.fieldnames or []):
            p.error('CSV requires image_id,task,gt,pred columns')
        rows=list(reader)
    if not rows: p.error('CSV has no labeled examples; cannot report accuracy')
    result=evaluate(rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print('Saved:',args.out)


if __name__=='__main__': main()
