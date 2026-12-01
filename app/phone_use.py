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


def associate_phone_riders(motorcycles, people, min_overlap=.20):
    """Prefer actual lower-body contact to a large expanded motorcycle ROI.

    Dense traffic makes the expanded regions of adjacent bikes overlap. Reject
    true ties, not merely candidates whose expanded ROIs happen to be similar.
    This association is local to phone review, not the occupancy module.
    """
    from .violation_engine import overlap_fraction
    pairs = {}
    for pid, p in people.items():
        if not _valid_box(p): continue
        px,py,qx,qy = map(float,p); pw=qx-px; ph=qy-py
        ax=(px+qx)/2; ay=py+.82*ph
        lower=(px+.18*pw,py+.52*ph,qx-.18*pw,qy)
        scored=[]
        for mid,m in motorcycles.items():
            if not _valid_box(m): continue
            mx,my,nx,ny=map(float,m); mw=nx-mx; mh=ny-my
            if not (mx-.14*mw <= ax <= nx+.14*mw and my-.35*mh <= ay <= ny+.20*mh): continue
            expanded=overlap_fraction(p,m)
            if expanded < min_overlap: continue
            contact=_intersection_over_a(lower,(mx-.08*mw,my-.12*mh,nx+.08*mw,ny+.10*mh))
            if contact < .12: continue
            center=max(0.,1.-abs(ax-(mx+nx)/2)/max(.65*mw,1.))
            scored.append((.68*contact+.24*center+.08*expanded,mid))
        scored.sort(reverse=True)
        if not scored or (len(scored)>1 and scored[0][0]-scored[1][0]<.08): continue
        pairs.setdefault(scored[0][1],[]).append(pid)
    return pairs


def driver_review_candidates(pairs, people, motorcycles):
    """Reject ambiguous occupants but tolerate a foreground box clipped low.

    A plausible controller's upper body must extend above the vehicle's top.
    When two occupants both satisfy this, no driver-only heuristic is emitted.
    This does not prove which person is actually driving.
    """
    unique={}
    for mid,ids in pairs.items():
        mx,my,nx,ny=map(float,motorcycles[mid]); mh=ny-my
        plausible=[]
        for pid in ids:
            px,py,qx,qy=map(float,people[pid]); ph=qy-py
            if py+.20*ph <= my+.10*mh: plausible.append(pid)
        if len(plausible)==1: unique[plausible[0]]=mid
    return unique


def classify_phone_observations(
    detections: Sequence[dict], people: Mapping[int, tuple], motorcycles: Mapping[int, tuple],
    *, min_overlap: float = 0.23,
) -> list[dict]:
    """Make conservative, uniquely-associated observations; NO legal judgments.

    A phone-only bounding box yields 'phone_visible', never 'suspected_use'.
    Direct rider-phone-use class without an associated rider+vehicle is withheld.
    """
    riders_by_vehicle = associate_phone_riders(motorcycles, people, min_overlap=0.20)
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
            if kind == 'suspected_use':
                # Dedicated checkpoints sometimes box the rider + motorcycle.
                # Accept coverage of the person, rather than only coverage of
                # the large detection. A tie still remains unassigned.
                coverage = _intersection_over_a(person_box, box)
                if overlap < min_overlap and coverage < .60: continue
                overlap = max(overlap, .85*coverage)
            elif overlap < min_overlap:
                # A phone beside an ear can extend just beyond a person box.
                px,py,qx,qy=person_box; pw=qx-px; ph=qy-py
                if (box[2]-box[0])*(box[3]-box[1]) > .12*pw*ph: continue
                overlap = .80*_intersection_over_a(box,(px-.10*pw,py-.05*ph,qx+.10*pw,py+.75*ph))
                if overlap < .55: continue
            options.append((overlap, pid, mid))
        options.sort(reverse=True)
        if not options or (len(options) > 1 and options[0][0] - options[1][0] < 0.05):
            continue  # ambiguous assignment, or no clearly linked road user
        _, person_id, vehicle_id = options[0]
        # Keep spatially distinct phone boxes so a false helmet-shaped box
        # cannot suppress a smaller, valid phone beside the hand.
        key = (person_id, vehicle_id, kind, tuple(round(float(v), 1) for v in box)) 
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


def rider_phone_flags(observations, people, motorcycles, poses=None, headwear=None):
    """Promote uniquely linked upper-body phone candidates to review flags.

    A wrist near the phone strengthens evidence; geometry alone is suspicion only.
    One-hand flags require both wrists visible and one raised away from controls.
    """
    pairs = associate_phone_riders(motorcycles, people, min_overlap=.20)
    unique = driver_review_candidates(pairs,people,motorcycles)
    poses = poses or {}
    out = {}
    def point(k, idx):
        if k is None or len(k) < 17: return None
        x,y,c = map(float,k[idx][:3])
        return (x,y,c) if c >= .38 and all(map(math.isfinite,(x,y,c))) and (x!=0 or y!=0) else None
    # Evaluate both sources before choosing a flag. A low dedicated score must
    # not suppress the independent phone-object / wrist evidence.
    dedicated = {}
    phones = {}
    blocked = set()
    # Only positive headwear boxes from this same frame; no stale overlays.
    hats = [v['xyxy'] for v in (headwear or {}).values()
            if v.get('type') in {'helmet', 'sun_hat'} and _valid_box(v.get('xyxy'))]
    def overlaps_hat(box):
        return any(_intersection_over_a(box, hat) >= .60 for hat in hats)

    for item in sorted(observations, key=lambda x: x['confidence'], reverse=True):
        pid = item['person_id']
        if pid not in unique or item['vehicle_id'] != unique[pid]: continue
        if item['type'] == 'suspected_use':
            if overlaps_hat(item['xyxy']):
                blocked.add(pid)
            else:
                dedicated.setdefault(pid, item)
            continue
        if item['type'] != 'phone_visible': continue
        x1,y1,x2,y2 = item['xyxy']; px,py,qx,qy = people[pid]
        h=qy-py; w=qx-px; cx=(x1+x2)/2; cy=(y1+y2)/2
        if h<=0 or w<=0 or not (px-.12*w <= cx <= qx+.12*w and py <= cy <= py+.68*h): continue
        if (x2-x1)*(y2-y1) > .18*w*h: continue
        wrists=[point(poses.get(pid),i) for i in (9,10)]
        near=any(v and math.hypot(v[0]-cx,v[1]-cy) <= max(.15*h, .65*math.hypot(x2-x1,y2-y1)) for v in wrists)
        tight=any(v and v[2] >= .65 and math.hypot(v[0]-cx,v[1]-cy) <= .10*h for v in wrists)
        near_reliable=any(v and v[2] >= .55 and math.hypot(v[0]-cx,v[1]-cy) <= .15*h for v in wrists)
        # Permit a small phone at the edge of a hat only with precise wrist
        # corroboration; central or hat-sized detections are rejected.
        if overlaps_hat(item['xyxy']):
            edge_phone = tight and all(
                _intersection_over_a(item['xyxy'], hat) < .60 or (
                    (x2-x1)*(y2-y1) <= .42*(hat[2]-hat[0])*(hat[3]-hat[1])
                    and (cx < hat[0]+.18*(hat[2]-hat[0]) or cx > hat[2]-.18*(hat[2]-hat[0]))
                ) for hat in hats)
            if not edge_phone:
                blocked.add(pid)
                continue
        # Crown is not an ear/hand: without reliable wrist evidence do not
        # accept a phone box centered at the very top of the person's box.
        if cy < py+.16*h and not tight:
            blocked.add(pid)
            continue
        if all(wrists) and not near:
            blocked.add(pid)
            continue
        if not near_reliable and item['confidence'] < .60: continue
        if near_reliable and item['confidence'] < (.25 if tight else .30): continue
        strong=(near_reliable and item['confidence'] >= .65) or (tight and item['confidence'] >= .40)
        candidate=(dict(item,type='suspected_use',label='Nghi cầm điện thoại • cần xác minh',
                         evidence='phone_near_wrist' if near else 'phone_near_upper_body',
                         review_level='strong' if strong else 'review' if item['confidence'] >= .50 else 'weak'),tight,near_reliable)
        def rank(value):
            return (value[0]['review_level']=='strong', value[1], value[2], value[0]['confidence'])
        if pid not in phones or rank(candidate)>rank(phones[pid]): phones[pid]=candidate
    for pid in unique:
        direct=dedicated.get(pid)
        phone=phones.get(pid)
        if direct is None and phone is None: continue
        if phone is not None and (phone[0]['review_level']=='strong' or
            (direct is not None and direct['confidence'] >= .30 and phone[0]['confidence'] >= .30 and phone[2])):
            # Keep the actual object confidence, not a fabricated combined %.
            out[pid]=dict(phone[0],review_level='strong')
            if direct is not None:
                out[pid].update(evidence='dedicated_and_phone_wrist',dedicated_confidence=direct['confidence'])
        elif phone is not None:
            out[pid]=phone[0]
        elif direct is not None and pid not in blocked and direct['confidence'] >= .60:
            # Reliable wrists both near controls contradict a standalone
            # behavior prediction. No pose or occluded wrists stay uncertain.
            a,b = point(poses.get(pid),9),point(poses.get(pid),10)
            mx,my,nx,ny=map(float,motorcycles[unique[pid]])
            mw,mh=nx-mx,ny-my
            def on_controls(v):
                return v and v[2]>=.60 and mx-.16*mw<=v[0]<=nx+.16*mw and my-.30*mh<=v[1]<=my+.42*mh
            if not (on_controls(a) and on_controls(b)):
                # Dedicated prediction alone is never 'strong'.
                out[pid]=dict(direct,evidence='dedicated_model',review_level='review')
    for pid,mid in unique.items():
        if pid in out: continue
        k=poses.get(pid); a,b=point(k,9),point(k,10); sa,sb=point(k,5),point(k,6)
        if not all((a,b,sa,sb)): continue
        px,py,qx,qy=people[pid]; h=qy-py
        mx,my,nx,ny=motorcycles[mid]; mw=nx-mx; mh=ny-my
        if h<=0 or mw<=0 or mh<=0: continue
        shoulder=(sa[1]+sb[1])/2
        def control(v): return mx-.16*mw <= v[0] <= nx+.16*mw and my-.30*mh <= v[1] <= my+.42*mh
        def raised(v): return v[1] <= shoulder+.10*h and v[1] < my-.18*mh
        head=[point(k,i) for i in (0,1,2,3,4)]
        def near_head(v):
            # A visible wrist near the face/ear is stronger than a raw
            # difference in wrist heights, even for a foreshortened rider.
            return v[1] < shoulder+.06*h and any(q and math.hypot(v[0]-q[0],v[1]-q[1]) <= .13*h for q in head)
        gesture=(control(a) and near_head(b) or control(b) and near_head(a)) and abs(a[1]-b[1]) >= .11*h
        asymmetry=(control(a) and raised(b) or control(b) and raised(a)) and abs(a[1]-b[1]) >= .18*h
        if gesture or asymmetry:
            out[pid]={'type':'suspected_one_hand','label':'Nghi lái một tay • cần xác minh',
                      'confidence':round(min(a[2],b[2],sa[2],sb[2]),4), 'xyxy':people[pid],
                      'person_id':pid,'vehicle_id':mid,'model_class':'pose_wrist_heuristic',
                      'evidence':'wrist_near_head_other_near_controls' if gesture else 'two_visible_wrists_asymmetric','status':'can_xac_minh',
                      'review_level':'pose_only'}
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

    def predict(self, frame, people: Mapping[int, tuple], motorcycles: Mapping[int, tuple], *, max_crops=3, headwear=None) -> list[dict]:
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
        pairs = associate_phone_riders(motorcycles, people, min_overlap=.20)
        existing = classify_phone_observations(raw, people, motorcycles)
        covered = {x['person_id'] for x in existing if x['type']=='suspected_use' and x['confidence']>=.65}
        h,w = frame.shape[:2]
        # Fair scheduling: one dedicated crop per rider before any second crop.
        # Rotate sampled video frames instead of always favoring the first bike.
        candidates=[(mid,pid) for mid,ids in pairs.items() for pid in ids]
        cursor=getattr(self,'_crop_cursor',0) % max(1,len(candidates))
        candidates=candidates[cursor:]+candidates[:cursor]
        self._crop_cursor=cursor+max_crops
        selected=candidates[:max_crops]
        for pass_no in (0,1):
            for mid,pid in selected:
                if self.model is None or self.last_diagnostics.get("dedicated_error") or pid in covered or self.last_diagnostics['crops'] >= max_crops:
                    continue
                px,py,qx,qy = people[pid]
                mx,my,nx,ny = motorcycles[mid]
                pad = max(8, .30*(qx-px))
                windows = [(px-pad,py-pad,qx+pad,qy+pad),
                           (min(px,mx)-pad,py-pad,max(qx,nx)+pad,max(qy,ny)+pad)]
                xa,ya,xb,yb=windows[pass_no]
                x1=max(0,int(xa)); x2=min(w,int(xb))
                y1=max(0,int(ya)); y2=min(h,int(yb))
                if x2-x1 < 20 or y2-y1 < 20: continue
                crop=frame[y1:y2,x1:x2]
                scale=min(2.0,max(1.0,640/max(crop.shape[:2])))
                if scale>1: crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                try: infer(crop,(x1,y1),scale,conf=max(.25,self.conf-.20))
                except Exception as exc:
                    self.last_diagnostics['dedicated_error']=str(exc); break
                self.last_diagnostics['crops']+=1
                covered.update(x['person_id'] for x in classify_phone_observations(raw,people,motorcycles) if x['type']=='suspected_use' and x['confidence']>=.65)
        # Separate COCO model prevents changing the main tracker's predictor state.
        # Always corroborate dedicated detections, even at high confidence.
        generic = getattr(self, 'object_model', None)
        poses = {}
        self.last_diagnostics['generic_crops']=0
        unique=driver_review_candidates(pairs,people,motorcycles)
        # A unique plausible controller takes priority over foreground occluders.
        for mid,pid in selected:
            if pid not in unique: continue  # driver vs passenger ambiguous
            if len(poses) >= max_crops: break
            px,py,qx,qy=people[pid]; pad=max(8,.20*(qx-px))
            x1=max(0,int(px-pad)); x2=min(w,int(qx+pad)); y1=max(0,int(py-pad)); y2=min(h,int(qy+pad))
            if x2-x1<20 or y2-y1<20: continue
            crop=frame[y1:y2,x1:x2]
            poses[pid]=None
            if generic is not None:
                # Whole-person crop, then a tighter upper-body/hand/ear crop.
                # The second pass magnifies tiny phones without resampling the
                # annotated display frame. Low scores need wrist evidence.
                for x0,y0,x3,y3 in ((x1,y1,x2,y2),(max(0,int(px-.28*(qx-px))),y1,min(w,int(qx+.28*(qx-px))),min(h,int(py+.65*(qy-py))))):
                    if x3-x0<20 or y3-y0<20: continue
                    try:
                        im=frame[y0:y3,x0:x3]
                        result=generic.predict(im,classes=self.object_ids,conf=.18,imgsz=832,device=self.device,verbose=False)[0]
                        self.last_diagnostics['generic_crops']+=1
                        for b in (result.boxes if result.boxes is not None else []):
                            ax,ay,bx,by=map(float,b.xyxy[0].tolist())
                            raw.append({'class_name':'cell_phone','xyxy':(ax+x0,ay+y0,bx+x0,by+y0),'confidence':float(b.conf.item())})
                    except Exception as exc:
                        self.last_diagnostics['object_error']=str(exc); break
            pose=getattr(self,'pose_model',None)
            if pose is not None:
                try:
                    best=None; best_quality=-1
                    # A full-body pose can miss small/occluded wrists. Retry
                    # with a larger upper-body view, preserving original coordinates.
                    windows=[(x1,y1,x2,y2),(max(0,int(px-.25*(qx-px))),y1,min(w,int(qx+.25*(qx-px))),min(h,int(py+.76*(qy-py))))]
                    for x0,y0,x3,y3 in windows:
                        if x3-x0<20 or y3-y0<20: continue
                        r=pose.predict(frame[y0:y3,x0:x3],conf=.25,imgsz=832,device=self.device,verbose=False)[0]
                        self.last_diagnostics['pose_passes']=self.last_diagnostics.get('pose_passes',0)+1
                        matches=[]
                        if r.keypoints is not None and r.boxes is not None:
                            for box,k in zip(r.boxes.xyxy.tolist(),r.keypoints.data.tolist()):
                                if len(k)!=17 or any(len(v)<3 for v in k): continue
                                bb=(box[0]+x0,box[1]+y0,box[2]+x0,box[3]+y0)
                                if _intersection_over_a(bb,people[pid])>.60 and _intersection_over_a(people[pid],bb)>.36:
                                    points=[(v[0]+x0,v[1]+y0,v[2]) if v[0]!=0 or v[1]!=0 else (0.,0.,0.) for v in k]
                                    matches.append((_intersection_over_a(people[pid],bb),points))
                        matches.sort(key=lambda t:t[0],reverse=True)
                        if matches and (len(matches)==1 or matches[0][0]-matches[1][0]>.15):
                            points=matches[0][1]
                            # Prefer the *same* pose with stronger wrist/shoulder
                            # observations, never combine joints from two people.
                            quality=2*min(points[9][2],points[10][2])+min(points[5][2],points[6][2])
                            if quality>best_quality: best,best_quality=points,quality
                            if all(points[i][2]>=.55 for i in (5,6,9,10)): break
                    poses[pid]=best
                except Exception as exc: self.last_diagnostics['pose_error']=str(exc)
            # A phone near a hand or ear can occupy only a few pixels in the
            # full-body crop. Retry around visible wrists at native resolution.
            # Preserve coordinates; no invented object or confidence.
            if generic is not None and poses.get(pid) is not None:
                for wrist in (9,10):
                    if self.last_diagnostics.get('wrist_crops',0) >= min(8,max_crops): break
                    xx,yy,cc=poses[pid][wrist][:3]
                    if cc<.55 or not (0<=xx<w and 0<=yy<h): continue
                    radius=max(18,min(140,.20*(qy-py)))
                    if any(normalize_label(v['class_name']) in PHONE_ONLY_CLASSES and v['confidence']>=.45 and math.hypot((v['xyxy'][0]+v['xyxy'][2])/2-xx,(v['xyxy'][1]+v['xyxy'][3])/2-yy)<radius*.55 for v in raw): continue
                    x0,y0=max(0,int(xx-radius)),max(0,int(yy-radius))
                    x3,y3=min(w,int(xx+radius)),min(h,int(yy+radius))
                    if x3-x0<16 or y3-y0<16: continue
                    try:
                        r=generic.predict(frame[y0:y3,x0:x3],classes=self.object_ids,conf=.15,imgsz=640,device=self.device,verbose=False)[0]
                        self.last_diagnostics['wrist_crops']=self.last_diagnostics.get('wrist_crops',0)+1
                        self.last_diagnostics['generic_crops']+=1
                        for b in (r.boxes if r.boxes is not None else []):
                            ax,ay,bx,by=map(float,b.xyxy[0].tolist())
                            raw.append({'class_name':'cell_phone','xyxy':(ax+x0,ay+y0,bx+x0,by+y0),'confidence':float(b.conf.item())})
                    except Exception as exc:
                        self.last_diagnostics['object_error']=str(exc); break
        raw.sort(key=lambda x:x['confidence'],reverse=True)
        observations=classify_phone_observations(raw,people,motorcycles)
        evidence=rider_phone_flags(observations,people,motorcycles,poses,headwear=headwear)
        phone_raw=[x for x in raw if normalize_label(x.get('class_name','')) in PHONE_USE_CLASSES | PHONE_ONLY_CLASSES]
        self.last_diagnostics.update(phone_candidates=len(phone_raw), linked_candidates=len(observations), scanned_riders=len(selected), driver_candidates=len(unique), people=len(people), motorcycles=len(motorcycles))
        self.last_diagnostics.update(pose_count=sum(v is not None for v in poses.values()), coco=generic is not None, pose=getattr(self,"pose_model",None) is not None)
        self.last_diagnostics.update(status='checked', raw=len(raw), associated=len(evidence), riders=sum(map(len,pairs.values())))
        return evidence
