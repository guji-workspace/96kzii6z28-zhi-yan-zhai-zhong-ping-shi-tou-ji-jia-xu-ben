import sys;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from colfit import *
from PIL import ImageDraw
NC,NR=12,18
def phase_fit(v,lo,hi):
    best=None
    for p in np.arange(lo,hi,0.25):
        ang=(v/p)%1*2*np.pi;z=np.exp(1j*ang).mean();R=abs(z)
        if best is None or R>best[0]: best=(R,p,(np.angle(z)/(2*np.pi))%1)
    return best
def window(v,p,off,n):
    k=np.round(v/p-off).astype(int)
    ks=np.arange(k.min(),k.max()+1)
    cnt=np.array([((k>=s)&(k<s+n)).sum() for s in ks])
    s=ks[cnt.argmax()];return s,cnt.max()
def grid(i):
    a,st,red=boxes(i)
    cx=red[:,0]+red[:,2]/2.;cy=red[:,1]+red[:,3]/2.
    Rx,px,ox=phase_fit(cx,148,157);Ry,py,oy=phase_fit(cy,121,128)
    sx,nx=window(cx,px,ox,NC);sy,ny=window(cy,py,oy,NR)
    x0=(sx+ox-0.5)*px;y0=(sy+oy-0.5)*py
    # residuals
    inside=(cx>=x0)&(cx<x0+NC*px)&(cy>=y0)&(cy<y0+NR*py)
    dx=np.abs(((cx-x0)/px)%1-0.5)*px;dy=np.abs(((cy-y0)/py)%1-0.5)*py
    return dict(a=a,st=st,red=red,px=px,py=py,x0=x0,y0=y0,Rx=Rx,Ry=Ry,inside=inside.mean(),dx=np.median(dx[inside]),dy=np.median(dy[inside]))
def draw(g,w=800):
    a=g['a'];im=Image.fromarray(np.where(a,0,255).astype(np.uint8)).convert('RGB');dr=ImageDraw.Draw(im)
    for c in range(NC+1):
        x=g['x0']+c*g['px'];dr.line([x,g['y0'],x,g['y0']+NR*g['py']],fill=(255,0,0),width=5)
    for r in range(NR+1):
        y=g['y0']+r*g['py'];dr.line([g['x0'],y,g['x0']+NC*g['px'],y],fill=(0,160,0),width=3)
    im.thumbnail((w,int(w*1.415)));return im
if __name__=='__main__':
    ims=[]
    for i in map(int,sys.argv[2:]):
        g=grid(i);print(i,'px=%.1f py=%.1f x0=%d y0=%d Rx=%.2f Ry=%.2f inside=%.2f dx=%.1f dy=%.1f'%(g['px'],g['py'],g['x0'],g['y0'],g['Rx'],g['Ry'],g['inside'],g['dx'],g['dy']))
        ims.append(draw(g,600))
    m=Image.new('RGB',(600*len(ims),ims[0].size[1]),'white')
    for k,im in enumerate(ims): m.paste(im,(k*600,0))
    m.save(sys.argv[1])
