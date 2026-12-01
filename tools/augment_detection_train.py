"""Controlled augmentation of YOLO training images only.

Does not modify validation/test, does not invent OCR strings or labels, and
never claims synthetic degradation substitutes for collecting real scenes.
"""
from __future__ import annotations
import argparse
import random
import zlib
from pathlib import Path
import cv2
import numpy as np

EXTS = {'.png','.jpg','.jpeg','.webp','.bmp'}


def augment(image: np.ndarray, kind: str, rng: random.Random):
    if kind == 'low_light':
        value = rng.uniform(0.64, 0.88)
        return np.clip((image.astype(np.float32)/255.0)**rng.uniform(1.15,1.45)*255.0*value,
                       0,255).astype(np.uint8)
    if kind == 'motion_blur':
        length = rng.choice([3,5])
        kernel = np.zeros((length,length),np.float32)
        if rng.random() < 0.5:
            kernel[length//2,:] = 1.0/length
        else:
            kernel[:,length//2] = 1.0/length
        return cv2.filter2D(image, -1, kernel)
    if kind == 'gaussian_noise':
        noise = np.random.default_rng(rng.getrandbits(32)).normal(0,rng.uniform(2,6),image.shape)
        return np.clip(image.astype(np.float32)+noise, 0,255).astype(np.uint8)
    if kind == 'jpeg':
        quality=rng.randint(66,85)
        ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY,quality])
        return cv2.imdecode(buf,cv2.IMREAD_COLOR) if ok else image.copy()
    raise ValueError(kind)


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',type=Path,required=True,help='Folder containing images/train and labels/train')
    ap.add_argument('--seed',type=int,default=47)
    ap.add_argument('--per-image',type=int,default=1,choices=[1,2])
    args=ap.parse_args(argv)
    root=args.dataset
    img_dir=root/'images'/'train'
    lbl_dir=root/'labels'/'train'
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        ap.error('Expected images/train and labels/train')
    paths=[p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS and '_aug47_' not in p.stem]
    rng=random.Random(args.seed)
    kinds=['low_light','motion_blur','gaussian_noise','jpeg']
    count=0
    for p in paths:
        image=cv2.imread(str(p))
        if image is None: continue
        label=lbl_dir/(p.stem+'.txt')
        if not label.is_file(): continue
        for idx in range(args.per_image):
            kind=kinds[(zlib.crc32(p.name.encode())+idx+args.seed)%len(kinds)]
            dest=img_dir/(p.stem+f'_aug47_{kind}_{idx}.jpg')
            if dest.exists(): continue
            enhanced=augment(image,kind,rng)
            if not cv2.imwrite(str(dest),enhanced,[cv2.IMWRITE_JPEG_QUALITY,90]):continue
            (lbl_dir/(dest.stem+'.txt')).write_bytes(label.read_bytes())
            count+=1
    print(f'[OK] created {count} deterministic training-only augmentations; test/val unchanged.')

if __name__=='__main__': main()
