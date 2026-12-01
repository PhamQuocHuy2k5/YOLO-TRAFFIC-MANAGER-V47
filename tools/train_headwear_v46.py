# -*- coding: utf-8 -*-
"""Train+evaluate a dedicated three-class headwear detector for YOLO Traffic Manager V46.

This script does NOT generate labels or claim a trained model without actual training data.
Train only from licensed/trusted sources; keep independent test split.
"""
from __future__ import annotations
import argparse, collections, datetime, hashlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ['helmet', 'sun_hat', 'no_helmet']
EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}

def inspect_dataset(folder: Path, minimum_train=100, minimum_eval=20):
    folder=folder.resolve()
    problems=[]; stats={}; digests={}
    for split in ('train', 'val', 'test'):
        img_dir=folder/'images'/split; lbl_dir=folder/'labels'/split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            problems.append(f'Missing split images/labels: {split}'); continue
        images=sorted(x for x in img_dir.iterdir() if x.is_file() and x.suffix.lower() in EXTS)
        boxes=collections.Counter(); labels_seen=0
        if not images: problems.append(f'No images in {split}')
        for img in images:
            # Filename stems must be unique for robust label file association.
            lbl=lbl_dir/(img.stem+'.txt')
            if not lbl.exists(): problems.append(f'Missing label file (empty allowed): {lbl}'); continue
            for line_id,line in enumerate(lbl.read_text(encoding='utf-8-sig').splitlines(),1):
                if not line.strip(): continue
                parts=line.split()
                if len(parts)!=5:
                    problems.append(f'Invalid YOLO line {lbl}:{line_id}'); continue
                try:
                    cls=int(parts[0]); coords=[float(x) for x in parts[1:]]
                    if cls not in range(3) or not all(0<=v<=1 for v in coords) or coords[2]<=0 or coords[3]<=0:
                        raise ValueError
                    boxes[ALLOWED[cls]]+=1; labels_seen+=1
                except ValueError: problems.append(f'Invalid values {lbl}:{line_id}')
            # Do not train on near-duplicate frames across splits; exact duplicate guard.
            digest=hashlib.sha256(img.read_bytes()).hexdigest()
            if digest in digests and digests[digest]!=split:
                problems.append(f'Exact image duplicated across splits: {img} vs {digests[digest]}')
            digests[digest]=split
        stats[split]={'images':len(images),'boxes':dict(boxes)}
        required=minimum_train if split=='train' else minimum_eval
        for cls in ALLOWED:
            if boxes[cls]<required:
                problems.append(f'Not enough {cls} in {split}: {boxes[cls]} < {required}')
    if len(problems)>35: problems=problems[:35]+['... truncated ...']
    return stats,problems

def write_yaml(folder: Path):
    import yaml
    contents={
       'path':str(folder.resolve()),
       'train':'images/train', 'val':'images/val', 'test':'images/test',
       'names':{i:c for i,c in enumerate(ALLOWED)},
    }
    out=folder/'data.generated.yaml'
    out.write_text(yaml.safe_dump(contents,allow_unicode=True,sort_keys=False),encoding='utf-8')
    return out

def main():
    ap=argparse.ArgumentParser(description='Audit, train, validate, and optionally install 3-class headwear detector')
    ap.add_argument('--data',default=str(ROOT/'dataset'/'headwear'))
    ap.add_argument('--audit-only',action='store_true',help='Check data, do not train')
    ap.add_argument('--pilot',action='store_true',help='Small experimental pilot, NOT production approval')
    ap.add_argument('--model',default='yolo11n.pt',help='Ultralytics YOLO pretrained base, from trusted source')
    ap.add_argument('--epochs',type=int,default=80)
    ap.add_argument('--imgsz',type=int,default=640)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--min-map50',type=float,default=0.70,help='Overall acceptance gate on held-out test')
    ap.add_argument('--min-class-ap50',type=float,default=0.55,help='Every class must pass test AP50')
    ap.add_argument('--install',action='store_true',help='Install to models/helmet.pt ONLY if quality gates pass')
    args=ap.parse_args()
    if args.epochs<1 or args.imgsz<320 or args.imgsz>1280 or args.imgsz%32!=0 or args.batch<1:
        ap.error('Invalid epochs/imgsz/batch')
    data=Path(args.data).resolve()
    stats,errors=inspect_dataset(data,minimum_train=1 if args.pilot else 100,minimum_eval=1 if args.pilot else 20)
    print('DATASET AUDIT',json.dumps(stats,ensure_ascii=False,indent=2))
    if errors:
        print('Cannot train. Dataset issues:'); print('\n'.join(' - '+e for e in errors)); return 2
    if args.audit_only:
        print('Dataset structure OK; no training was run.'); return 0
    try:
        from ultralytics import YOLO
        import torch
    except ImportError as ex:
        print('Missing dependencies:',ex); return 3
    yaml_path=write_yaml(data)
    run_name='headwear_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    device=0 if torch.cuda.is_available() else 'cpu'
    print('DEVICE',device, 'TRAINING',run_name)
    base=YOLO(args.model)
    result=base.train(
        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=device, patience=20, workers=0, project=str(ROOT/'runs_headwear'),
        name=run_name, exist_ok=False, cache=False, plots=True, seed=42)
    weights=Path(base.trainer.best)
    if not weights.is_file():
        print('Training finished but best.pt not found; not installing'); return 4
    final_model=YOLO(str(weights))
    names={int(k):str(v) for k,v in (final_model.names.items() if isinstance(final_model.names,dict) else enumerate(final_model.names))}
    if names != {0:'helmet',1:'sun_hat',2:'no_helmet'}:
        print('Unexpected model classes:',names); return 5
    metrics=final_model.val(data=str(yaml_path),split='test',imgsz=args.imgsz,
                            device=device,project=str(ROOT/'runs_headwear'),name=run_name+'_test',plots=True)
    overall=float(metrics.box.map50)
    per_class={}
    indices=list(getattr(metrics.box,'ap_class_index',range(3)))
    aps=list(getattr(metrics.box,'ap50',[]))
    for idx,ap50 in zip(indices,aps): per_class[ALLOWED[int(idx)]]=float(ap50)
    report={
        'timestamp':datetime.datetime.now().isoformat(), 'model':str(weights),
        'test_map50':overall,'test_ap50_by_class':per_class,
        'dataset':str(data),'counts':stats,'device':str(device),
        'passes_overall':overall>=args.min_map50,
        'passes_all_classes':all(per_class.get(c,0)>=args.min_class_ap50 for c in ALLOWED),
        'pilot':args.pilot,
    }
    report['pass']=report['passes_overall'] and report['passes_all_classes'] and not args.pilot
    report_file=weights.parent.parent/'V46_TRAINING_EVALUATION.json'
    report_file.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.install:
        if not report['pass']:
            print('QUALITY GATE FAILED or PILOT. Keeping existing helmet.pt unchanged.'); return 6
        dest=ROOT/'models'/'helmet.pt'; dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            backup=dest.with_name('helmet_backup_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.pt')
            shutil.copy2(dest,backup); print('Backup:',backup)
        shutil.copy2(weights,dest)
        print('INSTALLED',dest)
        cfg=ROOT/'config.ini'
        if cfg.exists():
            txt=cfg.read_text(encoding='utf-8-sig')
            import re
            txt=re.sub(r'(?m)^violation_helmet_model\s*=.*$', 'violation_helmet_model = models/helmet.pt', txt)
            txt=re.sub(r'(?m)^violation_helmet_enabled\s*=.*$', 'violation_helmet_enabled = yes', txt)
            cfg.write_text(txt,encoding='utf-8')
        print('Check label mapping and demo on real video before claiming success.')
    return 0

if __name__=='__main__': sys.exit(main())
