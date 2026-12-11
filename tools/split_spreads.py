#!/usr/bin/env python3
"""NCL 影印对开页 → 单叶：裁色卡与暗边、按书口拆分（右叶在前，竖排右开）。
用法: split_spreads.py <对开页jpg目录> <输出目录>"""
import sys, glob, os
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d

def paper_box(a):
    """纸面范围：左边 x<色卡起点；色卡起点取 x>1000 处亮度骤降。"""
    cm = uniform_filter1d(a.mean(0), 15)
    xr = next(x for x in range(1100, a.shape[1]) if cm[x] < 90)  # 色卡/黑底起
    xl = next(x for x in range(0, 200) if cm[x] > 120)
    rm = uniform_filter1d(a[:, xl:xr].mean(1), 15)
    yt = next(y for y in range(0, 200) if rm[y] > 100)
    yb = next(y for y in range(a.shape[0]-1, a.shape[0]-300, -1) if rm[y] > 100)
    return xl, yt, xr, yb

def main(src, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(src, '*.jpg'))):
        im = Image.open(f).convert('RGB'); a = np.asarray(im.convert('L')).astype(float)
        try:
            xl, yt, xr, yb = paper_box(a)
        except StopIteration:
            print('SKIP(非对开页?)', f); continue
        sub = a[yt:yb, xl:xr]
        # 书口：中段 1/3 宽内最暗列（含折痕阴影）
        w = sub.shape[1]; lo, hi = int(w*.4), int(w*.6)
        cm = uniform_filter1d(sub.mean(0), 9)
        sp = lo + int(np.argmin(cm[lo:hi])) + xl
        base = os.path.splitext(os.path.basename(f))[0]
        im.crop((sp, yt, xr, yb)).save(f'{out}/{base}_R.png')   # 右叶（先读）
        im.crop((xl, yt, sp, yb)).save(f'{out}/{base}_L.png')   # 左叶
        rows.append((base, xl, yt, xr, yb, sp))
    with open(os.path.join(out, 'boxes.tsv'), 'w') as g:
        g.write('src\txl\tyt\txr\tyb\tspine\n')
        for r in rows: g.write('\t'.join(map(str, r)) + '\n')
if __name__ == '__main__': main(*sys.argv[1:3])
