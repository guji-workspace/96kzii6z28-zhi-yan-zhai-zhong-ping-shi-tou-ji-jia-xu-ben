import sys;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from grid import phase_fit, NC, NR, draw
from colfit import boxes
import numpy as np
from PIL import Image, ImageDraw
def grid(i):
    a,st,red=boxes(i)
    cx=red[:,0]+red[:,2]/2.;cy=red[:,1]+red[:,3]/2.
    Rx,px,ox=phase_fit(cx,148,157);Ry,py,oy=phase_fit(cy,121,128)
    kx=np.round(cx/px-ox).astype(int);ky=np.round(cy/py-oy).astype(int)
    cnt=np.bincount(kx-kx.min());cols=np.nonzero(cnt>=3)[0]+kx.min()
    right=cols.max()                      # 竖排右起：最右一列有字的列＝第1列
    sx=right-NC+1
    # 行：以底为锚。整列写满的列末字落在第 18 行；眉批只在正文之上，不影响底边
    bots=[]
    for c in range(sx,right+1):
        m=(kx==c)
        if m.sum()>=8: bots.append(ky[m].max())
    # 底锚：至少两列末字落在同一行的最低一行（页码、版心小字不算大字，不干扰）
    vals,cn=np.unique(bots,return_counts=True) if bots else (np.array([ky.max()]),np.array([1]))
    sup=vals[cn>=2]
    sy=(sup.max() if len(sup) else vals.max())-NR+1; anchor='bottom2'
    tops=bots
    x0=(sx+ox-0.5)*px;y0=(sy+oy-0.5)*py
    inside=(cx>=x0)&(cx<x0+NC*px)&(cy>=y0)&(cy<y0+NR*py)
    below=(cy>=y0+NR*py)&(cx>=x0)&(cx<x0+NC*px)   # 网格下方仍有大字＝可能错位
    return dict(a=a,st=st,red=red,px=px,py=py,x0=x0,y0=y0,Rx=Rx,Ry=Ry,inside=inside.mean(),below=int(below.sum()),tops=tops,anchor=anchor)
if __name__=='__main__':
    L=list(map(int,sys.argv[2:]));ims=[]
    for i in L:
        g=grid(i);print(i,'x0=%d y0=%d in=%.2f below=%d'%(g['x0'],g['y0'],g['inside'],g['below']))
        im=draw(g,400);ImageDraw.Draw(im).text((5,5),str(i),fill=(0,0,255));ims.append(im)
    h=ims[0].size[1];m=Image.new('RGB',(400*5,h*((len(ims)+4)//5)),'white')
    for k,im in enumerate(ims): m.paste(im,((k%5)*400,(k//5)*h))
    m.save(sys.argv[1])
