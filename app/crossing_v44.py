"""Hình học đếm xe qua vạch, chống nhiễu track (không phải kiểm tra vi phạm).

V44: sử dụng giao điểm với đoạn thẳng tùy chỉnh thay vì chỉ kiểm tra tâm xe
ở phía trên/dưới một hàng pixel. Chỉ đếm sau khi đối tượng ổn định ở cả
hai phía, đủ vùng quan sát và đủ di chuyển, mỗi ID một lần.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import math

@dataclass(frozen=True)
class CountedCrossing:
    track_id: int
    class_name: str
    direction: str
    frame_index: int
    confidence: float
    x: float

class SegmentCrossingCounter:
    def __init__(self, a, b, *, band_px=8, stable_frames=2,
                 min_travel_px=14, max_gap_frames=15, margin_frac=0.03,
                 cooldown_frames=5, min_confidence=0.20):
        self.a, self.b = tuple(map(float,a)), tuple(map(float,b))
        dx=self.b[0]-self.a[0]; dy=self.b[1]-self.a[1]
        length=math.hypot(dx,dy)
        if length<10: raise ValueError('Vạch đếm phải là đoạn thẳng >=10px')
        self.dx,self.dy,self.length=dx,dy,length
        self.band=max(0.5,float(band_px)); self.stable=max(2,int(stable_frames))
        self.travel=max(0.5,float(min_travel_px)); self.max_gap=max(1,int(max_gap_frames))
        self.margin=max(0.0,float(margin_frac)); self.cooldown=max(1,int(cooldown_frames))
        self.min_conf=max(0.,min(1.,float(min_confidence)))
        self.states={}; self.counted=set(); self.events=[]
    def projection(self,x,y):
        return ((x-self.a[0])*self.dx+(y-self.a[1])*self.dy)/(self.length**2)
    def signed_distance(self,x,y):
        return (self.dx*(y-self.a[1])-self.dy*(x-self.a[0]))/self.length
    def update(self, track_id, class_name, box, frame_index, confidence,
               *, anchor='bottom_center'):
        if not (all(math.isfinite(float(v)) for v in box) and math.isfinite(float(confidence))): return None
        if float(confidence)<self.min_conf: return None
        x1,y1,x2,y2=map(float,box)
        if x2<=x1 or y2<=y1: return None
        x=(x1+x2)*0.5; y=(y1+y2)*0.5 if anchor=='center' else y2
        d=self.signed_distance(x,y)
        side=1 if d>=self.band else -1 if d<=-self.band else 0
        old=self.states.get(int(track_id))
        if old is None or frame_index<=old['frame'] or frame_index-old['frame']>self.max_gap:
            self.states[int(track_id)]={'frame':int(frame_index),'side':0,'candidate':side,'hits':1 if side else 0,
                                        'last_distance':d,'stable_distance':d, 'x':x,'y':y}
            return None
        old['frame']=int(frame_index);old['last_distance']=d;old['x']=x;old['y']=y
        if side==0: # vùng mờ: không xác định phía, không chuyển trạng thái
            old['candidate']=0;old['hits']=0;return None
        if old['candidate']!=side: old['candidate']=side;old['hits']=1
        else: old['hits']+=1
        if old['hits']<self.stable:return None
        if old['side']==0:
            old['side']=side;old['stable_distance']=d;return None
        if old['side']==side:
            if abs(d)>abs(old['stable_distance']):old['stable_distance']=d
            return None
        prev_d=old['stable_distance']
        old['side']=side;old['stable_distance']=d
        if int(track_id) in self.counted:return None
        if abs(prev_d)+abs(d)<self.travel:return None
        # Giao của đường đi 2 phía và đường đếm nằm trong đoạn vạch có giới hạn.
        # Với phép chiếu đơn giản, nội suy giữa vị trí theo phương tiếp tuyến.
        projected=self.projection(x,y)
        if projected < -self.margin or projected > 1+self.margin:return None
        self.counted.add(int(track_id))
        direction='A→B' if side==1 else 'B→A'
        event=CountedCrossing(int(track_id),str(class_name),direction,int(frame_index),float(confidence),x)
        self.events.append(event)
        return event
