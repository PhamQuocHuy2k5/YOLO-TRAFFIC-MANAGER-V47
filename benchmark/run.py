"""Independent bounding-box benchmark. No fabricated measurements; no app state changes."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ALIASES = {'motorbike':'motorcycle','pedestrian':'person',
           'motor cycle':'motorcycle','with helmet':'helmet','without helmet':'no helmet'}

def canon(s):
    s=' '.join(str(s).strip().lower().replace('_',' ').replace('-',' ').split())
    return ALIASES.get(s,s)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_coco(ann, root, classes, overrides=None):
    """Keep all negatives. Reject ambiguous/ignored targets rather than silently alter GT."""
    data=json.loads(Path(ann).read_text(encoding='utf-8-sig'))
    root=Path(root).resolve(); overrides=overrides or {}
    cats={int(c['id']):canon(overrides.get(c['name'],c['name'])) for c in data['categories']}
    imgs={}; gt=[]; seen=set(); counts=defaultdict(int)
    for im in data['images']:
        k=int(im['id']); p=(root/im['file_name']).resolve()
        if k in imgs or not p.is_relative_to(root) or not p.is_file(): raise ValueError(f'Duplicate/missing/unsafe image: {p}')
        w,h=int(im['width']),int(im['height'])
        if w<=0 or h<=0: raise ValueError('Invalid image dimensions')
        imgs[k]=(p,w,h)
    if not imgs: raise ValueError('No images in annotation')
    for a in data['annotations']:
        aid=int(a['id']); k=int(a['image_id']); c=int(a['category_id'])
        if aid in seen or k not in imgs or c not in cats: raise ValueError('Bad annotation ID/reference')
        seen.add(aid); label=cats[c]
        if label not in classes: continue
        if a.get('iscrowd') or a.get('ignore'): raise ValueError('Target crowd/ignore labels require official COCOeval; this evaluator refuses them.')
        x,y,w,h=map(float,a['bbox']); _,iw,ih=imgs[k]
        if not all(map(math.isfinite,(x,y,w,h))) or min(x,y)<0 or min(w,h)<=0 or x+w>iw+1e-4 or y+h>ih+1e-4: raise ValueError(f'Invalid bounding box: {aid}')
        gt.append((k,label,[x,y,x+w,y+h])); counts[label]+=1
    if any(not counts[c] for c in classes): raise ValueError('No ground truth for selected class(es): '+str([c for c in classes if not counts[c]])+'; available dataset categories: '+str(cats))
    return imgs,gt,dict(counts),cats

def overlap(a,b):
    x=max(a[0],b[0]); y=max(a[1],b[1]); r=min(a[2],b[2]); d=min(a[3],b[3])
    inter=max(0,r-x)*max(0,d-y)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.

def match(gt,pred,label,iou):
    g=defaultdict(list); p=defaultdict(list)
    for k,c,b in gt:
        if c==label:g[k].append(b)
    for k,c,b,s in pred:
        if c==label:p[k].append((float(s),b))
    # COCO-style maximum 100 predictions per image/category; stable ordering.
    ranked=sorted([(s,k,b) for k in sorted(p) for s,b in sorted(p[k],key=lambda a:-a[0])[:100]],key=lambda a:-a[0])
    used=defaultdict(set); scores=[]; tp=[]
    for s,k,b in ranked:
        best=max(((overlap(b,t),j) for j,t in enumerate(g[k]) if j not in used[k]),default=(0,-1))
        hit=best[0]>=iou
        if hit: used[k].add(best[1])
        scores.append(s); tp.append(int(hit))
    return np.array(scores),np.array(tp,dtype=int),sum(map(len,g.values()))

def ap101(tp,n):
    if not n: raise ValueError('AP undefined without positive ground truth')
    if not len(tp): return 0.
    recall=np.cumsum(tp)/n; precision=np.cumsum(tp)/np.arange(1,len(tp)+1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    idx=np.searchsorted(recall,np.linspace(0,1,101),side='left')
    return float(np.mean(np.r_[envelope,0.][idx]))

def metrics(gt,pred,classes,conf=.38):
    rows=[]
    for c in classes:
        s,t,n=match(gt,pred,c,.5); selected=s>=conf
        tp=int(t[selected].sum()); fp=int(selected.sum())-tp; fn=n-tp
        p=tp/(tp+fp) if tp+fp else 0.; r=tp/n
        aps=[ap101(match(gt,pred,c,k/100)[1],n) for k in range(50,100,5)]
        rows.append(dict(label=c,gt=n,tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,ap50=aps[0],ap50_95=float(np.mean(aps))))
    tp=sum(r['tp'] for r in rows); fp=sum(r['fp'] for r in rows); fn=sum(r['fn'] for r in rows)
    p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn)
    return dict(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,map50=float(np.mean([r['ap50'] for r in rows])),map50_95=float(np.mean([r['ap50_95'] for r in rows])),tp=tp,fp=fp,fn=fn,per_class=rows)

def save_report(out, result):
    out.mkdir(parents=True,exist_ok=False)
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    fields=['profile','label','gt','tp','fp','fn','precision','recall','f1','ap50','ap50_95']
    with (out/'per_class.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for run in result['runs']:
            for row in run['per_class']:w.writerow(dict(profile=run['profile'],**row))
    import xlsxwriter
    with xlsxwriter.Workbook(str(out/'benchmark.xlsx'),{'strings_to_formulas':False,'strings_to_urls':False}) as wb:
        head=wb.add_format({'bold':True,'bg_color':'#17365D','font_color':'white','text_wrap':True}); pct=wb.add_format({'num_format':'0.00%'}); num=wb.add_format({'num_format':'0.00'})
        sh=wb.add_worksheet('Tong quan'); names=['profile','model','imgsz','precision','recall','f1','map50','map50_95','inference_fps']
        sh.write_row(0,0,names,head); sh.set_column(0,1,25); sh.set_column(2,8,15); sh.freeze_panes(1,0)
        for i,r in enumerate(result['runs'],1):
            for j,k in enumerate(names):sh.write(i,j,r[k],pct if 3<=j<=7 else num if j==8 else None)
        chart=wb.add_chart({'type':'column'})
        for j in range(3,8):chart.add_series({'name':['Tong quan',0,j],'categories':['Tong quan',1,0,len(result['runs']),0],'values':['Tong quan',1,j,len(result['runs']),j]})
        chart.set_title({'name':'Detector benchmark'}); chart.set_y_axis({'min':0,'max':1,'num_format':'0%'}); sh.insert_chart('A7',chart)
        cl=wb.add_worksheet('Tung lop'); cl.write_row(0,0,fields,head); cl.set_column(0,1,22); cl.set_column(2,10,15); cl.freeze_panes(1,2); i=1
        for r in result['runs']:
            for row in r['per_class']:
                for j,k in enumerate(fields):cl.write(i,j,r['profile'] if j==0 else row[k],pct if j>=6 else None)
                i+=1
        meta=wb.add_worksheet('Phuong phap'); meta.set_column(0,0,25); meta.set_column(1,1,110); meta.write_row(0,0,['Field','Value'],head)
        for i,(k,v) in enumerate(((k,v) for k,v in result.items() if k!='runs'),1):meta.write_row(i,0,[k,json.dumps(v,ensure_ascii=False)])
    lines=['# Đánh giá định lượng bộ phát hiện đối tượng', '',f"Tập: {result['dataset']} / {result['split']}; {result['image_count']} ảnh. Thiết bị: {result['device']}.", '', '| Cấu hình | Precision | Recall | F1 | mAP50 | mAP50:95 | FPS suy luận |','|---|---:|---:|---:|---:|---:|---:|']
    for r in result['runs']:lines.append('| '+r['profile']+' | '+' | '.join(f'{r[k]:.2%}' for k in ['precision','recall','f1','map50','map50_95'])+f" | {r['inference_fps']:.2f} |")
    lines += ['', 'P/R/F1 micro tại IoU=0,50 và ngưỡng confidence được ghi trong metrics.json. AP dùng nội suy 101 điểm, trung bình theo lớp và IoU từ 0,50 đến 0,95; tối đa 100 dự đoán/ảnh/lớp. Đây là triển khai COCO-style cho bbox thường, không phải kết quả xác nhận bằng COCOeval chính thức.', 'FPS là 1000 / trung bình thời gian inference do Ultralytics báo; không bao gồm OCR, tracking, giao diện hoặc SQL.', 'Kết quả này chỉ đánh giá detector trên lớp có nhãn, không suy rộng sang toàn bộ phần mềm. Không dùng test để chọn cấu hình. Chỉ công bố sau khi đối chiếu nhãn và nguồn dữ liệu.']
    (out/'doan_bo_sung_bao_cao.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--annotations',required=True,type=Path); a.add_argument('--images',required=True,type=Path); a.add_argument('--dataset',required=True); a.add_argument('--split',choices=['val','test'],required=True)
    a.add_argument('--classes',default='bicycle,motorcycle,car,bus,truck'); a.add_argument('--mapping',type=Path,help='Explicit JSON source-name to target-name mapping'); a.add_argument('--model',default='yolo11s.pt'); a.add_argument('--sizes',nargs='+',type=int,default=[640,768]); a.add_argument('--models',nargs='+',help='Override --model with a list of checkpoints'); a.add_argument('--device',default='auto'); a.add_argument('--confidence',type=float,default=.38); a.add_argument('--nms-iou',type=float,default=.52); a.add_argument('--output',type=Path,default=Path('outputs/benchmark')); a.add_argument('--check-only',action='store_true')
    args=a.parse_args(); classes=list(dict.fromkeys(canon(c) for c in args.classes.split(',') if c.strip()))
    if not classes or not .001<=args.confidence<=1 or not 0<args.nms_iou<=1 or any(s<320 or s%32 for s in args.sizes):a.error('Invalid classes, thresholds or image size (multiple of 32, >=320)')
    if args.split=='test' and not args.check_only and (len(args.models or [args.model])!=1 or len(args.sizes)!=1):a.error('Use exactly one locked model and size on test; compare candidates on val.')
    override=json.loads(args.mapping.read_text(encoding='utf-8-sig')) if args.mapping else {}
    imgs,gt,counts,cats=load_coco(args.annotations,args.images,classes,override)
    print('Images:',len(imgs),'Ground truth:',counts,'Dataset mapping:',cats,flush=True)
    # Require actual image decoding and original dimensions, including negative images.
    from PIL import Image
    manifest=hashlib.sha256()
    for k,(p,w,h) in sorted(imgs.items()):
        with Image.open(p) as im:
            if im.size!=(w,h):raise ValueError(f'Dimension mismatch: {p}')
            im.verify()
        manifest.update(f'{k}:{sha(p)}\n'.encode())
    if args.check_only:return
    import torch,ultralytics
    from ultralytics import YOLO
    device=('0' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    label=torch.cuda.get_device_name(int(device)) if str(device).isdigit() and torch.cuda.is_available() else str(device)
    result=dict(dataset=args.dataset,split=args.split,image_count=len(imgs),counts=counts,source_class_mapping=cats,annotation_sha256=sha(args.annotations),images_sha256=manifest.hexdigest(),device=label,torch=torch.__version__,ultralytics=ultralytics.__version__,platform=platform.platform(),confidence=args.confidence,nms_iou=args.nms_iou,prediction_floor=.001,max_det=450,method='COCO-style AP101; max 100 per image/class; no crowd; micro P/R/F1 at IoU .50; FP32',runs=[])
    out=args.output/time.strftime('%Y%m%d-%H%M%S')
    raw_runs=[]
    for model_path in args.models or [args.model]:
        model=YOLO(model_path); model_names={int(k):canon(v) for k,v in model.names.items()}
        ids=[k for k,v in model_names.items() if v in classes]
        if set(model_names[k] for k in ids)!=set(classes) or len(ids)!=len(classes):raise ValueError(f'Model label mismatch: {model_names}')
        weights=Path(str(model.ckpt_path)); weight_hash=sha(weights) if weights.is_file() else None
        for size in args.sizes:
            pred=[]; inference=[]
            kwargs=dict(imgsz=size,conf=.001,iou=args.nms_iou,classes=ids,max_det=450,device=device,half=False,verbose=False)
            model.predict(str(next(iter(imgs.values()))[0]),**kwargs)
            start=time.perf_counter()
            for i,(k,(p,w,h)) in enumerate(sorted(imgs.items()),1):
                r=model.predict(str(p),**kwargs)[0]; inference.append(float(r.speed['inference']))
                for box,c,score in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.cls.cpu().tolist(),r.boxes.conf.cpu().tolist()):pred.append((k,model_names[int(c)],box,score))
                if i%25==0 or i==len(imgs):print(f'{model_path}/{size}: {i}/{len(imgs)}',flush=True)
            wall_fps=len(imgs)/max(time.perf_counter()-start,1e-9)
            row=metrics(gt,pred,classes,args.confidence); row.update(profile=f'{Path(model_path).stem}-{size}',model=model_path,imgsz=size,weight_sha256=weight_hash,model_class_mapping=model_names,inference_fps=1000/max(float(np.mean(inference)),1e-9),wall_fps=wall_fps); result['runs'].append(row)
            raw_runs.append({'profile':row['profile'],'predictions':pred})
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
    save_report(out,result)
    (out/'predictions.json').write_text(json.dumps(raw_runs,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print('Saved:',out.resolve())

if __name__=='__main__':main()
