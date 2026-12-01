"""Vietnamese labels and original vector pictograms; no emoji/font asset dependency."""
from functools import lru_cache
from pathlib import Path
import os
import unicodedata
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .config import TRAFFIC_CLASSES

@lru_cache(maxsize=64)
def icon_image(kind, size=22, color=(220,239,255)):
    im=Image.new('RGBA',(64,64)); d=ImageDraw.Draw(im)
    c=tuple(color)+(255,); w=5
    def line(p): d.line(p,fill=c,width=w,joint='curve')
    def wheel(x,y,r=7): d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=4)
    if kind=='person':
        d.ellipse((25,5,39,19),fill=c); line([(32,23),(32,42)]); line([(17,32),(32,24),(47,32)]); line([(20,58),(32,42),(44,58)])
    elif kind in ('bicycle','motorcycle'):
        wheel(13,45,10); wheel(51,45,10); line([(13,45),(26,25),(36,45),(13,45),(33,45),(45,22),(51,45)]); line([(23,24),(32,24)]); line([(42,20),(50,20)])
        if kind=='motorcycle': d.rounded_rectangle((23,30,44,43),radius=4,fill=c); line([(20,29),(33,29)])
    elif kind=='truck':
        d.rounded_rectangle((4,13,39,44),radius=3,outline=c,width=4); line([(39,24),(50,24),(59,34),(59,45),(39,45)]); wheel(16,49); wheel(49,49)
    elif kind=='bus':
        d.rounded_rectangle((7,10,57,47),radius=5,outline=c,width=4); line([(10,31),(54,31)]); line([(24,12),(24,30)]); line([(40,12),(40,30)]); wheel(17,51); wheel(47,51)
    else:
        line([(7,34),(16,18),(46,18),(56,34)]); d.rounded_rectangle((5,32,59,46),radius=5,outline=c,width=4); wheel(16,49); wheel(48,49)
    return im.resize((size,size),Image.Resampling.LANCZOS)

@lru_cache(maxsize=16)
def label_font(size):
    windir=Path(os.environ.get('WINDIR',r'C:\Windows'))/'Fonts'
    for p in (windir/'segoeui.ttf',windir/'arial.ttf',Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')):
        try: return ImageFont.truetype(str(p),size)
        except OSError: pass
    return None

def ascii_text(s):
    return ''.join(c for c in unicodedata.normalize('NFD',s.replace('đ','d').replace('Đ','D')) if not unicodedata.combining(c)).encode('ascii','replace').decode()

def render_label(frame, text, x, y, color, kind=None, above=True):
    """Render only small BGR patch; preserve video speed and Vietnamese accents."""
    h,w=frame.shape[:2]; size=max(14,min(23,round(h/48)))
    font=label_font(size)
    if font is None:
        text=ascii_text(text)
        font=ImageFont.load_default()
    rgb=tuple(int(v) for v in color[::-1]); ink=(10,18,28)
    l,t,r,b=font.getbbox(text); ih=size+8; iw=max(1,r-l)+(size+6 if kind else 0)+10
    patch=Image.new('RGB',(iw,ih),rgb); d=ImageDraw.Draw(patch)
    if kind:
        icon=icon_image(kind,size,ink); patch.paste(icon,(3,4),icon)
    d.text((size+7 if kind else 5,(ih-(b-t))//2-t),text,font=font,fill=ink)
    x=max(0,min(int(x),max(0,w-iw))); y=max(0,min(int(y)-ih if above else int(y),max(0,h-ih)))
    ph,pw=min(ih,h-y),min(iw,w-x)
    if ph>0 and pw>0: frame[y:y+ph,x:x+pw]=np.asarray(patch)[:ph,:pw,::-1]

def draw_traffic_box(frame, kind, xyxy, conf, color, track_id=-1):
    x1,y1,x2,y2=map(lambda v:int(round(v)),xyxy)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
    label=TRAFFIC_CLASSES.get(kind,kind)+(f' #{track_id}' if track_id>=0 else '')+f' {conf:.0%}'
    render_label(frame,label,x1,y1,color,kind)
