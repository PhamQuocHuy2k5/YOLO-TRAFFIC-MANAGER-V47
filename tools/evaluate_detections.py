"""Offline, repeatable per-class IoU matching for labeled vehicle/person/sign datasets.

Input: JSON list of {'image_id': str, 'class': str, 'box': [x1,y1,x2,y2],
                        'confidence': float (predictions only)}.
Outputs a JSON report. Does NOT claim to compute mAP; it computes P/R/F1 @ fixed IoU.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def iou(a, b):
    left, top = max(a[0],b[0]), max(a[1],b[1])
    right, bottom = min(a[2],b[2]), min(a[3],b[3])
    intersection = max(0.,right-left)*max(0.,bottom-top)
    area_a = max(0.,a[2]-a[0])*max(0.,a[3]-a[1])
    area_b = max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    union = area_a+area_b-intersection
    return intersection/union if union else 0.


def evaluate(truth, predictions, minimum_confidence=.25, minimum_iou=.50):
    gt = defaultdict(list)
    pred = defaultdict(list)
    for row in truth:
        gt[(str(row['image_id']),str(row['class']))].append(row['box'])
    for row in predictions:
        if float(row.get('confidence',1)) >= minimum_confidence:
            pred[(str(row['image_id']),str(row['class']))].append(row)
    counts = defaultdict(lambda: {'tp':0,'fp':0,'fn':0})
    for key in set(gt)|set(pred):
        label = key[1]
        remaining = set(range(len(gt[key])))
        for p in sorted(pred[key], key=lambda row:float(row.get('confidence',1)), reverse=True):
            options = [(iou(p['box'],gt[key][idx]),idx) for idx in remaining]
            best = max(options, default=(0,None))
            if best[0] >= minimum_iou:
                counts[label]['tp']+=1
                remaining.remove(best[1])
            else:
                counts[label]['fp']+=1
        counts[label]['fn']+=len(remaining)
    metrics={}
    for label,c in sorted(counts.items()):
        p = c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else None
        r = c['tp']/(c['tp']+c['fn']) if c['tp']+c['fn'] else None
        f1 = 2*p*r/(p+r) if p is not None and r is not None and p+r else None
        metrics[label]={**c,'precision':p,'recall':r,'f1':f1}
    return {'method':'Greedy matching, per-class, at fixed IoU and confidence',
            'iou_threshold':minimum_iou,'confidence_threshold':minimum_confidence,
            'classes':metrics,'note':'No mAP calculated. Use official YOLO val with ground truth to report mAP.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth', type=Path,required=True)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--confidence',type=float,default=.25)
    parser.add_argument('--iou',type=float,default=.5)
    a=parser.parse_args()
    if not 0<=a.confidence<=1 or not 0<a.iou<=1:parser.error('Invalid thresholds')
    report=evaluate(json.loads(a.truth.read_text(encoding='utf8')),
                    json.loads(a.predictions.read_text(encoding='utf8')),a.confidence,a.iou)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('Saved:',a.output)


if __name__=='__main__':main()
