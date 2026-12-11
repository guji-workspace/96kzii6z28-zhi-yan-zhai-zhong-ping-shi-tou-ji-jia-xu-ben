#!/usr/bin/env python3
"""以 12列×18行网格为基础，把一叶墨迹拆成三层：正文、眉批（网格上方）、侧批（网格内列缝与夹批）。
三层图与原图同尺寸（坐标不变），另出 JSON：网格参数＋各层连通域外框（原图像素坐标）。
用法: HLM_JP2=<jp2目录> layers.py <输出目录> <下标...>"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid2 import grid
from grid import NC, NR
from PIL import Image
CORE = 0.34      # 列心带：|列内位置-0.5|<CORE 视为正文带（列宽的 68%）
SMALL = 55       # 小字上限（px）：侧批字约 30–50px，正文字约 90–110px

def split(i):
    g = grid(i); a = g['a']; H, W = a.shape
    x0, y0, px, py = g['x0'], g['y0'], g['px'], g['py']
    x1, y1 = x0 + NC*px, y0 + NR*py
    # 先把笔画并成「字团」（膨胀 7px），按字团分类，再落回原像素
    body = np.zeros_like(a); top = np.zeros_like(a); side = np.zeros_like(a); other = np.zeros_like(a)
    # 1) 眉批：网格上缘以上的墨迹一律归眉批（按像素切，眉批与首行正文粘连也能分开）
    ycut = int(y0 + 4); xl = int(max(0, x0 - px*0.5))
    top[:ycut, xl:] = a[:ycut, xl:]; other[:ycut, :xl] = a[:ycut, :xl]
    a = a.copy(); a[:ycut, :] = False
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(a.astype(np.uint8), np.ones((7, 7), np.uint8)), connectivity=8)
    xx = np.arange(W); frac = ((xx - x0)/px) % 1.0
    core = (np.abs(frac - 0.5) < CORE+0.06)
    small_list = []; body_boxes = []
    for k in range(1, n):
        x, y, w, h, cnt = st[k]
        m = (lab[y:y+h, x:x+w] == k) & a[y:y+h, x:x+w]
        if m.sum() < 8: continue
        cx, cy = x + w/2, y + h/2
        big = max(w, h) > SMALL
        if not (x0 - 25 <= cx <= x1 + 25) or cy > y1 + py*0.6:
            (top if (cy < y0 and x + w > x0) else other)[y:y+h, x:x+w] |= m; continue
        if not big:
            small_list.append((x, y, w, h, m)); continue
        fc = core[x:x+w][None, :]                             # 大字团：列心带内归正文，列缝里的归侧批
        body[y:y+h, x:x+w] |= m & fc; side[y:y+h, x:x+w] |= m & ~fc
        body_boxes.append((x, y, x+w, y+h))
    bb = np.array(body_boxes) if body_boxes else np.zeros((0, 4))
    for x, y, w, h, m in small_list:                          # 小字团：落在正文字框内（含 10px 边）算正文笔画，否则侧批
        cx, cy = x + w/2, y + h/2
        hit = ((bb[:, 0]-10 <= cx) & (cx <= bb[:, 2]+10) & (bb[:, 1]-10 <= cy) & (cy <= bb[:, 3]+10)).any() if len(bb) else False
        (body if hit else side)[y:y+h, x:x+w] |= m
    # 3) 回收正文笔画尖：侧批里很小、且贴着正文的碎块还给正文
    sn, sl, ss, _ = cv2.connectedComponentsWithStats(side.astype(np.uint8), connectivity=8)
    near = cv2.dilate(body.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    for k in range(1, sn):
        x, y, w, h, c = ss[k]
        if max(w, h) <= 24:
            m = sl[y:y+h, x:x+w] == k
            if (m & near[y:y+h, x:x+w]).any():
                body[y:y+h, x:x+w] |= m; side[y:y+h, x:x+w] &= ~m
    return g, dict(正文=body, 眉批=top, 侧批=side, 其他=other)

def boxes(mask, dil=9):
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((dil, dil), np.uint8)), connectivity=8)
    return [[int(x), int(y), int(w), int(h)] for x, y, w, h, _ in st[1:] if w*h > 150]

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for i in map(int, sys.argv[2:]):
        g, L = split(i)
        rec = dict(leaf=i, size=list(g['a'].shape[::-1]), grid=dict(x0=round(float(g['x0']), 1), y0=round(float(g['y0']), 1), px=float(g['px']), py=float(g['py']), cols=NC, rows=NR), layers={})
        for name, m in L.items():
            Image.fromarray(np.where(m, 0, 255).astype(np.uint8)).convert('1').save(f'{out}/{i:03d}_{name}.png', optimize=True)
            rec['layers'][name] = dict(ink_px=int(m.sum()), boxes=boxes(m))
        json.dump(rec, open(f'{out}/{i:03d}.json', 'w'), ensure_ascii=False)
        print(i, {k: v['ink_px'] for k, v in rec['layers'].items()})
