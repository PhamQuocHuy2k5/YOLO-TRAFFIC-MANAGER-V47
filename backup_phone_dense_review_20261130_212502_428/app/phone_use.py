"""Opt-in, REVIEW-ONLY detection of possible phone use by road users.

Combine dedicated detections, COCO phone detections and optional pose evidence.
All observations are review flags, never a legal judgment.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import math
import re


PHONE_USE_CLASSES = {
    "rider_using_phone", "rider_using_mobile", "bike_rider_using_mobile",
    "bike_rider_riderusingmobile", "mobileusage", "phone_usage",
    "phone_use", "using_phone", "using_mobile", "using_mobile_phone", "driver_using_phone",
    "rider_phone_use", "biker_using_phone", "mobile_use",
}
PHONE_ONLY_CLASSES = {"phone", "mobile", "mobile_phone", "cell_phone", "smartphone"}


def normalize_label(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(value).lower())).strip("_")


def _intersection_over_a(box, container) -> float:
    x1 = max(float(box[0]), float(container[0]))
    y1 = max(float(box[1]), float(container[1]))
    x2 = min(float(box[2]), float(container[2]))
    y2 = min(float(box[3]), float(container[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    return inter / area


def _valid_box(box) -> bool:
    try:
        values = [float(v) for v in box]
        return len(values) == 4 and all(math.isfinite(v) for v in values) and values[2] > values[0] and values[3] > values[1]
    except (TypeError, ValueError, IndexError):
        return False


def classify_phone_observations(
    detections: Sequence[dict], people: Mapping[int, tuple], motorcycles: Mapping[int, tuple],
    *, min_overlap: float = 0.23,
) -> list[dict]:
    """Make conservative, uniquely-associated observations; NO legal judgments.

    A phone-only bounding box yields 'phone_visible', never 'suspected_use'.
    Direct rider-phone-use class without an associated rider+vehicle is withheld.
    """
    from .violation_engine import associate_riders

    riders_by_vehicle = associate_riders(motorcycles, people, min_overlap=0.20)
    associated = [(int(person_id), int(vehicle_id), people[person_id])
                  for vehicle_id, person_ids in riders_by_vehicle.items()
                  for person_id in person_ids if person_id in people]
    output = []
    seen = set()
    for item in detections:
        name = normalize_label(item.get("class_name", ""))
        kind = ("suspected_use" if name in PHONE_USE_CLASSES else
                "phone_visible" if name in PHONE_ONLY_CLASSES else "")
        box = item.get("xyxy")
        conf = float(item.get("confidence", 0))
        if not kind or not _valid_box(box) or not math.isfinite(conf) or not 0 <= conf <= 1:
            continue
        options = []
        for pid, mid, person_box in associated:
            overlap = _intersection_over_a(box, person_box)
            # A phone is very small, so intersection/phone area is meaningful.
            # Direct rider-use model boxes can span most of the rider's body.
            if overlap < min_overlap:
                continue
            options.append((overlap, pid, mid))
        options.sort(reverse=True)
        if not options or (len(options) > 1 and options[0][0] - options[1][0] < 0.05):
            continue  # ambiguous assignment, or no clearly linked road user
        _, person_id, vehicle_id = options[0]
        key = (person_id, vehicle_id, kind)
        if key in seen:
            continue
        seen.add(key)
        output.append({
            "type": kind,
            "label": ("Nghi dùng điện thoại • cần xác minh" if kind == "suspected_use"
                      else "Có điện thoại gần người • chưa xác định sử dụng"),
            "confidence": round(conf, 4),
            "xyxy": tuple(map(float, box)),
            "person_id": person_id,
            "vehicle_id": vehicle_id,
            "model_class": name,
            "status": "can_xac_minh",
        })
    return output


def rider_phone_flags(observations, people, motorcycles, poses=None):
    """Promote uniquely linked upper-body phone candidates to review flags.

    A wrist near the phone strengthens evidence; geometry alone is suspicion only.
    One-hand flags require both wrists visible and one raised away from controls.
    """
    from .violation_engine import associate_riders
    pairs = associate_riders(motorcycles, people, min_overlap=.20)
    unique = {ids[0]: mid for mid, ids in pairs.items() if len(ids) == 1}
    poses = poses or {}
    out = {}
    def point(k, idx):
        if k is None or len(k) < 17: return None
        x,y,c = map(float,k[idx][:3])
        return (x,y,c) if c >= .55 and all(map(math.isfinite,(x,y,c))) else None
    for item in sorted(observations, key=lambda x: (x['type']=='suspected_use', x['confidence']), reverse=True):
        pid = item['person_id']
        if pid not in unique or pid in out: continue
        if item['type']=='suspected_use':
            out[pid] = dict(item, evidence='dedicated_model'); continue
        x1,y1,x2,y2 = item['xyxy']; px,py,qx,qy = people[pid]
        h=qy-py; w=qx-px; cx=(x1+x2)/2; cy=(y1+y2)/2
        if h<=0 or w<=0 or not (px-.12*w <= cx <= qx+.12*w and py <= cy <= py+.68*h): continue
        if (x2-x1)*(y2-y1) > .18*w*h: continue
        wrists=[point(poses.get(pid),i) for i in (9,10)]
        near=any(v and math.hypot(v[0]-cx,v[1]-cy) <= max(.15*h, .65*math.hypot(x2-x1,y2-y1)) for v in wrists)
        # If visible wrists contradict a hand-held phone, keep only nearby-object observation.
        if all(wrists) and not near: continue
        out[pid]=dict(item,type='suspected_use',label='Nghi cầm điện thoại • cần xác minh',
                      evidence='phone_near_wrist' if near else 'phone_near_upper_body')
    for pid,mid in unique.items():
        if pid in out: continue
        k=poses.get(pid); a,b=point(k,9),point(k,10); sa,sb=point(k,5),point(k,6)
        if not all((a,b,sa,sb)): continue
        px,py,qx,qy=people[pid]; h=qy-py
        mx,my,nx,ny=motorcycles[mid]; mw=nx-mx; mh=ny-my
        if h<=0 or mw<=0 or mh<=0: continue
        shoulder=(sa[1]+sb[1])/2
        def control(v): return mx-.12*mw <= v[0] <= nx+.12*mw and my-.24*mh <= v[1] <= my+.36*mh
        def raised(v): return v[1] <= shoulder+.12*h and v[1] < my-.24*mh
        if (control(a) and raised(b) or control(b) and raised(a)) and abs(a[1]-b[1]) >= .22*h:
            out[pid]={'type':'suspected_one_hand','label':'Nghi lái một tay • cần xác minh',
                      'confidence':round(min(a[2],b[2],sa[2],sb[2]),4), 'xyxy':people[pid],
                      'person_id':pid,'vehicle_id':mid,'model_class':'pose_wrist_heuristic',
                      'evidence':'two_visible_wrists_asymmetric','status':'can_xac_minh'}
    return list(out.values())


class PhoneUseDetector:
    """Opt-in dedicated/COCO/pose inference. No automatic weight download."""

    def __init__(self, model_path: str | Path, *, conf: float = 0.45,
                 imgsz: int = 832, device: object = "cpu", object_model_path=None, pose_path=None):
        from ultralytics import YOLO
        self.model = None
        self.names = {}
        self.object_model = None
        self.pose_model = None
        self.warnings = []
        path = Path(model_path)
        if path.is_file() and path.stat().st_size >= 100_000:
            try:
                candidate = YOLO(str(path))
                names = candidate.names
                values = names.values() if isinstance(names, dict) else names
                if not ({normalize_label(n) for n in values} & PHONE_USE_CLASSES):
                    raise ValueError('Model lacks dedicated phone-use classes')
                self.model, self.names = candidate, names
            except Exception as exc: self.warnings.append('Dedicated model: '+str(exc))
        if object_model_path and Path(object_model_path).is_file():
            try:
                candidate = YOLO(str(object_model_path))
                names = candidate.names
                items = names.items() if isinstance(names,dict) else enumerate(names)
                self.object_ids = [int(i) for i,n in items if normalize_label(n) in PHONE_ONLY_CLASSES]
                if self.object_ids: self.object_model = candidate
            except Exception as exc: self.warnings.append('COCO model: '+str(exc))
        if pose_path and Path(pose_path).is_file():
            try: self.pose_model = YOLO(str(pose_path))
            except Exception as exc: self.warnings.append('Pose: '+str(exc))
        if self.model is None and self.object_model is None and self.pose_model is None:
            raise FileNotFoundError('No usable phone/COCO/pose model: '+ '; '.join(self.warnings))
        self.conf = max(0.10, min(float(conf), 0.95))
        self.imgsz = max(320, min(int(imgsz), 1280))
        self.device = device
        self.last_diagnostics = {}

    def predict(self, frame, people: Mapping[int, tuple], motorcycles: Mapping[int, tuple], *, max_crops=3) -> list[dict]:
        from .violation_engine import associate_riders
        import cv2
        self.last_diagnostics = {"status": "running", "raw": 0, "crops": 0, "associated": 0}
        raw = []
        def infer(image, offset=(0,0), scale=1.0, conf=None):
            result = self.model.predict(image, conf=self.conf if conf is None else conf,
                                        imgsz=self.imgsz, device=self.device, verbose=False)[0]
            for box in (result.boxes if result.boxes is not None else []):
                cls = int(box.cls.item())
                name = self.names[cls] if isinstance(self.names, dict) else self.names[cls]
                x1,y1,x2,y2 = [float(v) for v in box.xyxy[0].tolist()]
                ox,oy = offset
                raw.append({"class_name": name, "xyxy": (x1/scale+ox,y1/scale+oy,x2/scale+ox,y2/scale+oy),
                            "confidence": float(box.conf.item())})
        if self.model is not None:
            try: infer(frame)
            except Exception as exc: self.last_diagnostics["dedicated_error"] = str(exc)
        pairs = associate_riders(motorcycles, people, min_overlap=.20)
        existing = classify_phone_observations(raw, people, motorcycles)
        covered = {x['person_id'] for x in existing if x['type']=='suspected_use'}
        h,w = frame.shape[:2]
        for mid, ids in pairs.items():
            for pid in ids:
                if self.model is None or self.last_diagnostics.get("dedicated_error") or pid in covered or self.last_diagnostics['crops'] >= max_crops:
                    continue
                px,py,qx,qy = people[pid]
                mx,my,nx,ny = motorcycles[mid]
                # Try a rider crop first, then a wider rider + vehicle context.
                pad = max(8, .30*(qx-px))
                windows = [(px-pad,py-pad,qx+pad,qy+pad),
                           (min(px,mx)-pad,py-pad,max(qx,nx)+pad,max(qy,ny)+pad)]
                for xa,ya,xb,yb in windows:
                    if self.last_diagnostics['crops'] >= max_crops: break
                    x1=max(0,int(xa)); x2=min(w,int(xb))
                    y1=max(0,int(ya)); y2=min(h,int(yb))
                    if x2-x1 < 20 or y2-y1 < 20: continue
                    crop = frame[y1:y2,x1:x2]
                    scale = min(2.0, max(1.0, 640/max(crop.shape[:2])))
                    if scale > 1.0: crop = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                    try: infer(crop, (x1,y1), scale, conf=max(.30,self.conf-.15))
                    except Exception as exc:
                        self.last_diagnostics["dedicated_error"] = str(exc); break
                    self.last_diagnostics['crops'] += 1
                    if any(x['person_id']==pid and x['type']=='suspected_use'
                           for x in classify_phone_observations(raw, people, motorcycles)):
                        break
        # Separate COCO model prevents changing the main tracker's predictor state.
        generic = getattr(self, 'object_model', None)
        poses = {}
        for mid, ids in pairs.items():
            if len(ids) != 1: continue  # driver vs passenger ambiguous
            pid = ids[0]
            if len(poses) >= max_crops: break
            px,py,qx,qy=people[pid]; pad=max(8,.20*(qx-px))
            x1=max(0,int(px-pad)); x2=min(w,int(qx+pad)); y1=max(0,int(py-pad)); y2=min(h,int(qy+pad))
            if x2-x1<20 or y2-y1<20: continue
            crop=frame[y1:y2,x1:x2]
            poses[pid]=None
            if generic is not None and pid not in covered:
                try:
                    result=generic.predict(crop,classes=self.object_ids,conf=.30,imgsz=640,device=self.device,verbose=False)[0]
                    for b in (result.boxes if result.boxes is not None else []):
                        ax,ay,bx,by=map(float,b.xyxy[0].tolist())
                        raw.append({'class_name':'cell_phone','xyxy':(ax+x1,ay+y1,bx+x1,by+y1),'confidence':float(b.conf.item())})
                except Exception as exc: self.last_diagnostics['object_error']=str(exc)
            pose=getattr(self,'pose_model',None)
            if pose is not None:
                try:
                    r=pose.predict(crop,conf=.40,imgsz=640,device=self.device,verbose=False)[0]
                    # Only use a unique pose that overlaps the known rider.
                    candidates=[]
                    if r.keypoints is not None and r.boxes is not None:
                        for box,k in zip(r.boxes.xyxy.tolist(),r.keypoints.data.tolist()):
                            if len(k)!=17 or any(len(v)<3 for v in k): continue
                            bb=(box[0]+x1,box[1]+y1,box[2]+x1,box[3]+y1)
                            if _intersection_over_a(bb,people[pid])>.65 and _intersection_over_a(people[pid],bb)>.50:
                                candidates.append([(v[0]+x1,v[1]+y1,v[2]) for v in k])
                    if len(candidates)==1: poses[pid]=candidates[0]
                except Exception as exc: self.last_diagnostics['pose_error']=str(exc)
        raw.sort(key=lambda x:x['confidence'],reverse=True)
        evidence = rider_phone_flags(classify_phone_observations(raw, people, motorcycles), people, motorcycles, poses)
        self.last_diagnostics.update(pose_count=sum(v is not None for v in poses.values()), coco=generic is not None, pose=getattr(self,"pose_model",None) is not None)
        self.last_diagnostics.update(status='checked', raw=len(raw), associated=len(evidence), riders=sum(map(len,pairs.values())))
        return evidence
