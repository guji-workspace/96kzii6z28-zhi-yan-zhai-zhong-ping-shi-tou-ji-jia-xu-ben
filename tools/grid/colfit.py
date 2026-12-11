import os,glob,numpy as np,cv2,sys
from PIL import Image
fs=sorted(glob.glob(''+os.environ.get('HLM_JP2','/tmp/hlm/A/*')+'/*.jp2'))
def boxes(i):
    a=np.asarray(Image.open(fs[i]))<64
    n,lab,st,_=cv2.connectedComponentsWithStats(cv2.dilate(a.astype(np.uint8),np.ones((9,9),np.uint8)),connectivity=8)
    st=st[1:]
    red=st[(st[:,2]>=70)&(st[:,2]<=150)&(st[:,3]>=70)&(st[:,3]<=150)]
    return a,st,red
def fit(red,ncol_range=range(10,15)):
    cx=red[:,0]+red[:,2]/2.
    best=None
    for pitch in np.arange(130,200,0.5):
        ph=(cx/pitch)%1.0
        # circular mean concentration
        ang=ph*2*np.pi; R=np.hypot(np.cos(ang).mean(),np.sin(ang).mean())
        if best is None or R>best[0]: best=(R,pitch,np.angle(np.mean(np.exp(1j*ang)))/(2*np.pi)%1)
    R,pitch,off=best
    k=np.round(cx/pitch-off); 
    return R,pitch,off,int(k.min()),int(k.max()),np.bincount((k-k.min()).astype(int))
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        a,st,red=boxes(i)
        R,p,off,kmin,kmax,cnt=fit(red)
        print(i,'R=%.2f pitch=%.1f cols=%d'%(R,p,kmax-kmin+1),cnt.tolist())
