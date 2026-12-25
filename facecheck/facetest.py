"""Build test stacks from a run's thick.zarr. args: run. Needs facing.npz (layers printed flipped there: true layer = -k). Uses the raw scan only, never a reader.
snap   = every column shifted so the page's real face is layer 0 (face map smoothed, sigma 8 px)
blank  = snap, everything past the middle of the air gap replaced by that column's own gap grey (facing sheet gone)
slide  = snap, the facing side replaced by the facing side from 450 px (4.2 mm) further along
alone  = snap, our page replaced by gap grey, facing sheet untouched"""
import sys,os,json,shutil,numpy as np,numcodecs
from scipy import ndimage as n
from facing import load
r=sys.argv[1]; V=load(r); L,H,W=V.shape; q=np.load(f'out/{r}/facing.npz'); f=-q['face']; t=-q['top']
def sm(a,s=8):
    m=np.isfinite(a); b=np.where(m,a,0); w=n.gaussian_filter(m.astype('f4'),s)+1e-6; c=n.gaussian_filter(b.astype('f4'),s)/w
    far=w<.05; i=n.distance_transform_edt(far,return_distances=False,return_indices=True); return c[i[0],i[1]]
F=sm(f); M=sm((f+t)/2)-F; print(r,'face shift pct 5/50/95',np.percentile(F,(5,50,95)).round(1),'gap middle above face',np.percentile(M,(5,50,95)).round(1))
def shift(A,s):                                                                    # A(k+s(y,x),y,x), linear between layers
    O=np.empty(A.shape,'f4'); yy,xx=np.indices(s.shape)
    for k in range(L):
        z=np.clip(k+s,0,L-1); a=np.floor(z).astype(int); b=np.minimum(a+1,L-1); w=z-a; O[k]=A[a,yy,xx]*(1-w)+A[b,yy,xx]*w
    return O
S=shift(V,F); K=np.arange(L)[:,None,None]-39; yy,xx=np.indices((H,W)); mid=np.clip(np.rint(39+M).astype(int),0,L-1); g=n.gaussian_filter(np.minimum.reduce([S[np.clip(mid+j,0,L-1),yy,xx] for j in (-1,0,1)]),1)
w=np.clip(K-M+.5,0,1)                                                              # 0 on our side of the gap middle, 1 past it
Mr=np.roll(M,450,1); R=shift(np.roll(S,450,2),Mr-M)
out=dict(snap=S,blank=S*(1-w)+g*w,slide=S*(1-w)+R*w,alone=S*w+g*(1-w)); m=json.load(open(f'out/{r}/read_fl/thick.zarr/0/.zarray')); cd=numcodecs.get_codec(m['compressor']); c=m['chunks'][1]
for k,A in out.items():
    A=np.clip(np.rint(A),0,255).astype('u1'); z=f'out/{r}/ft/{k}.zarr'; os.makedirs(z,exist_ok=True)
    for x in ('.zattrs','.zgroup'): shutil.copy(f'out/{r}/read_fl/thick.zarr/{x}',z)
    os.makedirs(z+'/0',exist_ok=True); shutil.copy(f'out/{r}/read_fl/thick.zarr/0/.zarray',z+'/0/')
    for a in range(-(-H//c)):
        os.makedirs(f'{z}/0/0/{a}',exist_ok=True)
        for b in range(-(-W//c)):
            x=np.zeros((L,c,c),'u1'); y=A[:,a*c:a*c+c,b*c:b*c+c]; x[:,:y.shape[1],:y.shape[2]]=y; open(f'{z}/0/0/{a}/{b}','wb').write(cd.encode(x.tobytes()))
    print(k,'median grey by layer',{j:int(np.median(A[39+j][::7,::7])) for j in range(-9,16,3)},flush=True)
