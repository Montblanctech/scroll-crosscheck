"""Where is the sheet across the air gap, seen from our page? args: run marks.txt|- . Layers count from our traced page (0); minus = toward the scroll centre.
Writes out/<run>/facing.npz: face (first papyrus layer of our page), top (last papyrus layer of the facing sheet), in layers from 0, nan where no clear gap."""
import sys,json,numpy as np,tifffile,numcodecs
from scipy import ndimage as n
def load(r):
    z=f'out/{r}/read_fl/thick.zarr/0/'; m=json.load(open(z+'.zarray')); L,H,W=m['shape']; cl,c,_=m['chunks']; dc=numcodecs.get_codec(m['compressor']); V=np.zeros((L,H,W),'u1')
    for a in range(-(-H//c)):
        for b in range(-(-W//c)):
            try: x=np.frombuffer(dc.decode(open(z+f'0/{a}/{b}','rb').read()),'u1').reshape(cl,c,c)
            except FileNotFoundError: continue
            V[:,a*c:a*c+c,b*c:b*c+c]=x[:L,:H-a*c,:W-b*c]
    return V
if __name__=='__main__':
    r=sys.argv[1]; V=load(r)[::-1]; C=39;  # flipped: the gap is on the PLUS side on these runs, so every layer k below prints as true layer -k
    t=np.load(f'out/{r}/tifxyz_fl/facelock_conf.npy')>0; H,W=V.shape[1:]; T=np.kron(t,np.ones((4,4),bool))[:H,:W]
    S=np.stack([n.gaussian_filter(v.astype('f4'),1.5) for v in V[C-26:C+20]]); s0=26; m=S[s0+2:s0+10][:,T]; pap=np.median(m[m>95]); air=S<pap*.8; print(r,'papyrus',round(float(pap)),'trusted px',int(T.sum()))
    # our face: nearest air->papyrus step within -8..+8; then walk back through the gap to the facing sheet
    face=np.full((H,W),np.nan); best=np.full((H,W),99)
    for k in range(-8,9):
        e=air[s0+k-1]&~air[s0+k]&~air[s0+k+1]&(abs(k)<best); face[e]=k; best[e]=abs(k)
    top=np.full((H,W),np.nan); f=np.nan_to_num(face,nan=0).astype(int); live=~np.isnan(face)
    for d in range(1,19):
        i=np.clip(s0+f-1-d,0,None); ii=np.indices((H,W)); p=~air[i,ii[0],ii[1]]; h=live&p; top[h]=(f-1-d)[h]; live&=~p
    g=face-top-1; ok=T&~np.isnan(face); q=lambda x:np.nanpercentile(x,(10,50,90)).round(1)
    print('page face found %.2f of trusted; face at'%ok.sum().__truediv__(T.sum()),q(face[ok]),'gap width',q(g[ok]),'facing sheet edge at',q(top[ok]),'no sheet within 19: %.2f'%np.isnan(top[ok]).mean())
    print('facing sheet inside the readers window (-8..+8): %.2f ; inside -5..+11 (the +3 read): %.2f'%((top[ok]>=-8).mean(),(top[ok]>=-5).mean()))
    np.savez_compressed(f'out/{r}/facing.npz',face=face.astype('f4'),top=top.astype('f4'),pap=pap)
    print('median grey by layer, trusted:',{k:int(np.median(V[C+k][T])) for k in range(-24,19,3)})
    if len(sys.argv)>2:
        y=np.stack([tifffile.imread(f'out/{r}/tifxyz_fl/{a}.tif') for a in 'xyz'],-1).astype(float); rd=tifffile.imread(f'out/{r}/read_fl/ds_max_forward.tif'); print('reader map',rd.shape,rd.dtype)
        for l in open(sys.argv[2]):
            nme,*p=l.split(); D=np.linalg.norm(y-np.array(p,float),axis=-1); a,b=np.unravel_index(D.argmin(),D.shape)
            if D.min()>25: print(nme,'off this page',round(D.min())); continue
            w=np.s_[max(0,a*4-90):a*4+90,max(0,b*4-90):b*4+90]; R=rd if rd.shape==(H,W) else n.zoom(rd,(H/rd.shape[0],W/rd.shape[1]),order=1); k=R[w]>=(.5 if R.max()<=1.5 else 128); o=ok[w]
            Z=lambda M:'face %s gap %s facing %s'%tuple(np.nanmedian(u[w][M]).round(1) if M.any() else None for u in (face,g,top)); print(f'{nme:12s} off {D.min():.0f} | strokes n={int((k&o).sum())} {Z(k&o)} | around {Z(~k&o)}')
