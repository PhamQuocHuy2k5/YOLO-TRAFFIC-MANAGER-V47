"""Conservative, review-only motorcycle occupancy and helmet observations.

This module does not decide legal liability. A model is never substituted with
COCO labels; missing model/ambiguous association produces UNKNOWN, not 'no helmet'.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import csv
import json
import math


def overlap_fraction(person_box, moto_box):
    """Fraction of person's box within a padded motorcycle rider region."""
    px1,py1,px2,py2 = map(float, person_box)
    mx1,my1,mx2,my2 = map(float, moto_box)
    w,h=max(mx2-mx1,1),max(my2-my1,1)
    # Rider region extends above the vehicle, but not far sideways.
    x1,x2=mx1-.38*w,mx2+.38*w
    y1,y2=my1-1.9*h,my2+.15*h
    area=max((px2-px1)*(py2-py1),1)
    inter=max(0,min(px2,x2)-max(px1,x1))*max(0,min(py2,y2)-max(py1,y1))
    return inter/area


def associate_riders(motorcycles, people, min_overlap=.32):
    """Assign each tracked person to at most one tracked motorcycle.

    Conservative ROI geometry; perspective and occlusion can cause errors.
    """
    assignments = defaultdict(list)
    for pid,pbox in people.items():
        # A person standing near the vehicle may overlap the expanded rider ROI.
        # Require their lower-body anchor to sit over the motorcycle itself.
        px1,py1,px2,py2=map(float,pbox)
        if px2 <= px1 or py2 <= py1:
            continue
        anchor_x=(px1+px2)/2.0
        anchor_y=py1+0.85*(py2-py1)
        matches=[]
        for mid,mbox in motorcycles.items():
            mx1,my1,mx2,my2=map(float,mbox)
            mw=max(mx2-mx1,1.0); mh=max(my2-my1,1.0)
            if not (mx1-.12*mw <= anchor_x <= mx2+.12*mw
                    and my1-.42*mh <= anchor_y <= my2+.2*mh):
                continue
            score=overlap_fraction(pbox,mbox)
            if score>=min_overlap:
                matches.append((score,mid))
        if not matches: continue
        matches.sort(reverse=True)
        if len(matches)>1 and matches[1][0] >= matches[0][0]*.80:
            continue  # two vehicles equally plausible: refuse to infer
        assignments[matches[0][1]].append(pid)
    return dict(assignments)


@dataclass
class RiderObservation:
    track_id: int
    max_riders: int = 0
    consecutive: int = 0
    alert_sent: bool = False
    first_alert_frame: int | None = None
    last_frame: int = -1
    candidate_rider_ids: frozenset = frozenset()


class MotorcycleOccupancyTracker:
    def __init__(self, min_consecutive=3, overlap=.32):
        self.min_consecutive=max(2,int(min_consecutive))
        self.overlap=float(overlap)
        self.records={}
        self.events=[]

    def update(self, frame_index, motorcycles, people):
        pairs=associate_riders(motorcycles, people, self.overlap)
        for mid in motorcycles:
            riders=len(pairs.get(mid,[]))
            record=self.records.setdefault(mid,RiderObservation(mid))
            record.max_riders=max(record.max_riders,riders)
            # A missing/unprocessed frame breaks consecutive evidence.
            consecutive_frame = record.last_frame >= 0 and frame_index == record.last_frame + 1
            current_riders = frozenset(pairs.get(mid, []))
            # Require >=3 of the SAME person tracks across observations, not a
            # rotating group of pedestrians crossing behind the motorcycle.
            consistent = len(record.candidate_rider_ids & current_riders) >= 3
            if riders >= 3:
                if consecutive_frame and consistent:
                    record.consecutive += 1
                    record.candidate_rider_ids &= current_riders
                else:
                    record.consecutive = 1
                    record.candidate_rider_ids = current_riders
            else:
                record.consecutive = 0
                record.candidate_rider_ids = frozenset()
            record.last_frame = frame_index
            if record.consecutive>=self.min_consecutive and not record.alert_sent:
                record.alert_sent=True
                record.first_alert_frame=frame_index
                self.events.append({
                    'type':'motorcycle_3_plus_riders_review',
                    'label':'Nghi vấn xe máy chở từ 3 người - cần xác minh',
                    'track_id':mid,
                    'frame_index':frame_index,
                    'riders_observed':riders,
                    'status':'can_xac_minh',
                    'method':'ROI person-motorcycle association (heuristic)',
                })
        return pairs


def headwear_class_capabilities(names) -> dict:
    """Audit checkpoint vocabulary; binary helmet models cannot identify sun hats.

    Metadata capability is not validation accuracy. No weights are loaded here.
    """
    if isinstance(names, dict):
        raw = names.values()
    else:
        raw = names or []
    aliases = lambda value: str(value).strip().lower().replace(" ", "_").replace("-", "_")
    found = {aliases(x) for x in raw}
    positive = {'helmet', 'with_helmet', 'wearing_helmet'}
    negative = {'no_helmet','without_helmet','nohelmet','non_helmet','bare_head','withouthelmet'}
    sunhat = {'sun_hat','sunhat','sun_helmet','wide_brim_hat','bucket_hat',
              'straw_hat','non_safety_hat','ordinary_hat','cap','hat'}
    has_positive = bool(found & positive)
    has_negative = bool(found & negative)
    has_sunhat = bool(found & sunhat)
    return {
        'labels': sorted(found),
        'has_helmet': has_positive,
        'has_no_helmet': has_negative,
        'has_sun_hat': has_sunhat,
        'supports_three_way_labels': has_positive and has_negative and has_sunhat,
        'warning': ('' if (has_positive and has_negative and has_sunhat) else
                    'Model lacks all three explicit headwear labels; cannot reliably distinguish safety helmets from sun hats.'),
    }


def headwear_display_label(state: str, tentative: bool = False):
    """Student-demo UI policy: any detected headwear is displayed as 'Có mũ'.

    This is NOT a claim that the headwear is an approved motorcycle helmet.
    The raw type and tentative flag must be retained for audit and evaluation.
    """
    if state in ('helmet', 'sun_hat'):
        return 'Có mũ', 'Có mũ', (25, 185, 50)
    if state == 'no_helmet':
        return 'Không mũ', 'Không mũ', (20, 40, 235)
    return 'Không xác định', 'Không xác định', (140, 140, 140)


class OptionalHelmetDetector:
    """Explicit model with classes for no-helmet; never guess from COCO person."""
    def __init__(self, model_path, conf=.45, device='cpu', image_size=832, show_binary_helmet_candidate=False, show_binary_no_helmet_candidate=False):
        path=Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f'Chưa có model mũ bảo hiểm chuyên dụng: {path}')
        from ultralytics import YOLO
        self.model=YOLO(str(path))
        self.names=self.model.names
        self.capabilities = headwear_class_capabilities(self.names)
        self.supports_sun_hat = self.capabilities["supports_three_way_labels"]
        self.show_binary_helmet_candidate = bool(show_binary_helmet_candidate)
        self.show_binary_no_helmet_candidate = bool(show_binary_no_helmet_candidate)
        all_names=[str(v).strip().lower().replace(' ','_').replace('-','_') for v in self.names.values()]
        self.negative={'no_helmet','without_helmet','nohelmet','non_helmet','bare_head','withouthelmet'}
        self.positive={'helmet','with_helmet','wearing_helmet'}
        # Sunhat is only recognized when a three-class (or more) model was
        # trained with this explicit label. A binary helmet/no-helmet model
        # cannot reliably tell a protective helmet from a fabric sunhat.
        self.sunhat={'sun_hat','sunhat','sun_helmet','wide_brim_hat','bucket_hat',
                     'straw_hat','non_safety_hat','ordinary_hat','cap','hat'}
        if not (set(all_names)&self.negative and set(all_names)&self.positive):
            raise ValueError('Model mũ phải có nhãn cả helmet và no_helmet (hoặc tương đương); hãy kiểm tra metadata trước')
        self.conf=float(conf)
        self.device=device
        # Higher head detail than Ultralytics default 640. Keep bounded on 4GB GPUs.
        requested = max(320, min(1024, int(image_size)))
        self.image_size = ((requested + 31) // 32) * 32

    def _predict_crop(self, frame, offset=(0,0), size=None):
        results=self.model.predict(frame,conf=self.conf,imgsz=size or self.image_size,device=self.device,verbose=False)[0]
        detected=[]
        for box in (results.boxes if results.boxes is not None else []):
            name=str(self.names[int(box.cls.item())]).strip().lower().replace(' ','_').replace('-','_')
            if name not in self.negative|self.positive|self.sunhat: continue
            xyxy=[float(x) for x in box.xyxy[0].tolist()]
            conf=float(box.conf.item())
            if not all(math.isfinite(n) for n in xyxy+[conf]):continue
            xyxy=[v+offset[i%2] for i,v in enumerate(xyxy)]
            kind = ('no_helmet' if name in self.negative else
                    'sun_hat' if name in self.sunhat else 'helmet')
            # V46 strict headwear: a binary checkpoint does NOT have evidence
            # separating cloth sun hats from protective helmets (or bare heads).
            # Never present either binary label as an actionable conclusion.
            # A dedicated, validated 3+ class checkpoint can emit the labels.
            if not self.supports_sun_hat:
                # Binary positive predictions may be shown as TENTATIVE only.
                # A 2-class checkpoint cannot distinguish helmets from sun hats;
                # never use these positives as legal evidence or declare violations.
                if self.show_binary_helmet_candidate and kind == 'helmet':
                    detected.append({
                        'type': 'helmet', 'xyxy': xyxy,
                        'confidence': round(conf, 4),
                        'tentative': True,
                        'reason': 'binary_helmet_candidate_cannot_exclude_sun_hat',
                    })
                elif (getattr(self, 'show_binary_no_helmet_candidate', False)
                      and kind == 'no_helmet' and conf >= max(.70, self.conf)):
                    # Explicit negative prediction only; display candidate, never violation.
                    detected.append({'type': 'no_helmet', 'xyxy': xyxy,
                                     'confidence': round(conf, 4), 'tentative': True,
                                     'reason': 'binary_negative_cannot_exclude_ordinary_hat'})
                else:
                    detected.append({
                        'type': 'unknown', 'xyxy': xyxy,
                        'confidence': round(conf, 4),
                        'reason': 'binary_headwear_cannot_distinguish_sun_hat',
                    })
                continue
            detected.append({'type':kind, 'xyxy':xyxy, 'confidence':round(conf,4)})
        return detected

    def predict(self, frame, people=None, max_rois=4):
        detected=self._predict_crop(frame)
        if not people: return detected
        h,w=frame.shape[:2]
        # Retry unresolved heads on original pixels, without color-based classification.
        resolved=resolve_helmet_heads(people,detected)
        unmatched=[(pid,p) for pid,p in people.items() if pid not in resolved or (resolved[pid].get("type") == "no_helmet" and resolved[pid].get("tentative"))]
        for pid,p in unmatched[:max_rois]:
            x1,y1,x2,y2=map(float,p); pw=x2-x1; ph=y2-y1
            if pw<12 or ph<25: continue
            a,b=max(0,int(x1-.12*pw)),max(0,int(y1-.08*ph))
            c,d=min(w,int(x2+.12*pw)),min(h,int(y1+.45*ph))
            if c-a<12 or d-b<12: continue
            crop=frame[b:d,a:c]
            detected.extend(self._predict_crop(crop,(a,b),size=min(self.image_size,640)))
        return detected


def resolve_helmet_heads(people, detections):
    """Pick one observation per uniquely matched person; conflicting labels become unknown."""
    matched=defaultdict(list)
    for item in detections:
        if item.get('type') not in {'helmet','no_helmet','sun_hat'}: continue
        bx=item.get('xyxy',())
        if len(bx)!=4 or not all(math.isfinite(float(v)) for v in bx): continue
        cx,cy=(bx[0]+bx[2])/2,(bx[1]+bx[3])/2
        bw,bh=bx[2]-bx[0],bx[3]-bx[1]
        # Reject chest/hand objects and boxes spanning the whole upper body.
        hits=[pid for pid,(x1,y1,x2,y2) in people.items()
              if x1<=cx<=x2 and y1-.05*(y2-y1)<=cy<=y1+.36*(y2-y1)
              and .15*(x2-x1)<=bw<=1.02*(x2-x1) and 0<bh<=.40*(y2-y1)
              and .45<=bw/bh<=2.8
              and bx[3]<=y1+.53*(y2-y1)]
        if len(hits)==1: matched[hits[0]].append(item)
    return {pid:max(items,key=lambda i:float(i.get('confidence',0))) for pid,items in matched.items()
            if len({i['type'] for i in items})==1}



def aggregate_helmet_observations(linked, people, detections):
    """Aggregate helmet labels per rider, then per motorcycle.

    One uncovered rider + another helmeted rider is still suspicious; labels
    on the SAME rider that conflict must be treated as unknown. Ambiguous
    detections (head box matches multiple riders) are ignored.
    """
    per_person = {}
    per_confidence = {}
    for detected in detections:
        bx = detected.get('xyxy', ())
        if len(bx) != 4:
            continue
        cx, cy = (bx[0]+bx[2])/2, (bx[1]+bx[3])/2
        hits=[]
        for mid,pids in linked.items():
            for pid in pids:
                if pid not in people:
                    continue
                x1,y1,x2,y2=people[pid]
                if x1 <= cx <= x2 and y1 <= cy <= y1+(y2-y1)*.58:
                    hits.append((mid,pid))
        if len(hits) != 1:
            continue
        mid,pid=hits[0]
        state=detected.get('type')
        if state not in {'helmet','no_helmet','sun_hat'}:
            continue
        if state == 'no_helmet' and detected.get('tentative'):
            state = 'sun_hat'  # inconclusive for safety-helmet events
        key=(mid,pid)
        old=per_person.get(key)
        # A model explicitly identifying a sunhat must NEVER trigger an
        # automatic no-helmet finding. Mixed labels are also inconclusive.
        if state == 'sun_hat' or old == 'unknown':
            per_person[key] = 'unknown'
        else:
            per_person[key] = state if old is None or old == state else 'unknown'
        per_confidence[key]=max(float(detected.get('confidence',0)),per_confidence.get(key,0))
    by_motorcycle={}
    confidences={}
    for (mid,pid),state in per_person.items():
        if state == 'no_helmet':
            by_motorcycle[mid]='no_helmet'
            confidences[mid]=max(confidences.get(mid,0),per_confidence[mid,pid])
        elif state == 'helmet' and by_motorcycle.get(mid) != 'no_helmet':
            by_motorcycle[mid]='helmet'
    return by_motorcycle,confidences


class HelmetEvidenceTracker:
    """Require consecutive sampled no-helmet observations, not lifetime hit count.

    `observations` maps motorcycle track IDs to `no_helmet`, `helmet` or
    `unknown`. A missing vehicle, contradicting helmet, or frame gap resets
    the streak. Events are deduplicated by motorcycle track, for human review.
    """
    def __init__(self, min_hits=3):
        self.min_hits = max(2, int(min_hits))
        self.records = {}  # motorcycle -> (last_sample, hit_streak, alerted)

    def update(self, sample_index, observations):
        alerts = []
        for mid in set(self.records) | set(observations):
            prev_sample, prev_streak, alerted = self.records.get(mid, (-2, 0, False))
            status = observations.get(mid, 'unknown')
            consecutive = prev_sample == sample_index - 1
            streak = prev_streak + 1 if status == 'no_helmet' and consecutive else (1 if status == 'no_helmet' else 0)
            if streak >= self.min_hits and not alerted:
                alerts.append(mid)
                alerted = True
            self.records[mid] = (sample_index, streak, alerted)
        return alerts

def export_review_events(output_video, events):
    """UTF-8 JSON + UTF-8 BOM CSV; no legal conclusions, no fake plate."""
    path=Path(output_video)
    js=path.with_name(path.stem+'_nghi_van.json')
    cs=path.with_name(path.stem+'_nghi_van.csv')
    js.write_text(json.dumps({'schema_version':'1.0','warning':'Chi la nghi van AI; can nguoi xem lai, khong tu dong ket luan vi pham.', 'events':events},ensure_ascii=False,indent=2),encoding='utf-8')
    keys=['type','label','track_id','frame_index','riders_observed','status','method','evidence_image','confidence']
    with cs.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        writer.writeheader();writer.writerows(events)
    return js,cs
