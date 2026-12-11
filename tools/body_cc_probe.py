#!/usr/bin/env python3
"""二值本单叶：连通域大小分类试验。正文字（红）约 70–150px 见方；批语更小或与正文粘连（蓝）。
用法: body_cc_probe.py <jp2 目录> <下标...> <输出png>   （需 opencv、numpy、Pillow）"""
import sys, glob, numpy as np, cv2
from PIL import Image, ImageDraw
d = sys.argv[1]; idx = [int(x) for x in sys.argv[2:-1]]; out = sys.argv[-1]
fs = sorted(glob.glob(d + '/*.jp2')); ims = []
for i in idx:
    a = np.asarray(Image.open(fs[i])) < 64
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(a.astype(np.uint8), np.ones((9, 9), np.uint8)), connectivity=8)
    im = Image.fromarray(np.where(a, 0, 255).astype(np.uint8)).convert('RGB'); dr = ImageDraw.Draw(im)
    for x, y, w, h, _ in st[1:]:
        dr.rectangle([x, y, x+w, y+h], outline=(255, 0, 0) if 70 <= w <= 150 and 70 <= h <= 150 else (0, 0, 255), width=4)
    im.thumbnail((800, 1130)); ims.append(im)
m = Image.new('RGB', (800*len(ims), 1130), 'white')
for k, im in enumerate(ims): m.paste(im, (k*800, 0))
m.save(out)
