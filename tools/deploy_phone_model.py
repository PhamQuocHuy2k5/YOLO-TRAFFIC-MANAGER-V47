"""Install a locally trained 'phone_use' detector ONLY after held-out validation.

Never download or trust arbitrary weights automatically. PYTORCH .pt can
execute arbitrary Python; only use your own trusted training run.
"""
import argparse
import datetime
import json
import shutil
from pathlib import Path


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True,help='Prepared data.yaml WITH independent test split')
    ap.add_argument('--min-map50',type=float,default=0.65)
    ap.add_argument('--install',action='store_true',help='Explicitly opt-in after viewing results')
    ap.add_argument('--model-path',type=Path,default=Path('models/phone_use.pt'))
    ns=ap.parse_args(argv)
    if not ns.weights.is_file(): ap.error('Missing trusted trained checkpoint')
    if not ns.data.is_file(): ap.error('Missing labeled held-out test dataset YAML')
    import yaml
    spec=yaml.safe_load(ns.data.read_text(encoding='utf-8'))
    if 'test' not in spec: ap.error('An independent test split is required')
    from ultralytics import YOLO
    model=YOLO(str(ns.weights))
    names=model.names
    name_list=[str(v) for _,v in sorted(names.items())] if isinstance(names,dict) else list(names)
    if name_list!=['phone_use']: ap.error(f'Wrong classes: {name_list}. Need only phone_use')
    results=model.val(data=str(ns.data.resolve()),split='test',plots=True)
    map50=float(results.box.map50)
    report={'weights':str(ns.weights.resolve()),'test_map50':map50,'min_map50':ns.min_map50,
            'status':'passed' if map50>=ns.min_map50 else 'failed',
            'warning':'mAP50 alone does not prove field safety; manually review false positives and rider association.'}
    target=Path('outputs/phone_use_validation.json');target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    if not ns.install: return 0
    if map50<ns.min_map50: raise SystemExit('Quality gate failed, existing model unchanged')
    ns.model_path.parent.mkdir(parents=True,exist_ok=True)
    if ns.model_path.exists():
        dest=ns.model_path.with_name('phone_use_backup_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.pt')
        shutil.copy2(ns.model_path,dest)
        print('[BACKUP]',dest)
    shutil.copy2(ns.weights,ns.model_path)
    print('[INSTALLED]',ns.model_path)
    print('Enable phone-use switch in GUI; default remains OFF until explicit action.')
    return 0

if __name__=='__main__': raise SystemExit(main())
