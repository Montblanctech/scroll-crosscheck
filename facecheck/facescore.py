"""Score the facing-sheet test. args: run marks|- out.png . Per mark: lit share (>=128) in a 180 px box, forward/reverse, for snap blank alone slide. Rule in logs/BREAKS.md 12/24 22:20."""
import sys,os,numpy as np,tifffile,cv2
r,mk,out=sys.argv[1:4]; y=np.stack([tifffile.imread(f'out/{r}/tifxyz_fl/{a}.tif') for a in 'xyz'],-1).astype(float); t=np.load(f'out/{r}/tifxyz_fl/facelock_conf.npy')>0; S=('snap','blank','alone','slide'); B=[]
I={(m,s,d):tifffile.imread(f'out/{r}/ft/{s}_{m}_{d}.tif').astype(float) for m in ('v4','m4','v3') for s in S for d in ('forward','reverse') if os.path.exists(f'out/{r}/ft/{s}_{m}_{d}.tif')}
H,W=next(iter(I.values())).shape; T=np.kron(t,np.ones((4,4),bool))[:H,:W]
for m in ('v4','m4','v3'):
    print(m,'whole page',{s:tuple(round(float((I[m,s,d][T]>=128).mean()),3) for d in ('forward','reverse')) for s in S if (m,s,'reverse') in I})
if mk!='-':
    for l in open(mk):
        n,*p=l.split(); D=np.linalg.norm(y-np.array(p,float),axis=-1); a,b=np.unravel_index(D.argmin(),D.shape)
        if D.min()>25: continue
        w=np.s_[max(0,a*4-90):a*4+90,max(0,b*4-90):b*4+90]; B.append((b*4,a*4)); v={}
        for m in ('v4','m4','v3'):
            f=[float((I[m,s,'forward'][w]>=128).mean()) for s in S]; q=[x/max(f[0],1e-6) for x in f]; v[m]='OUR PAGE' if q[1]>=.6 and q[2]<=.25 else 'FACING' if q[2]>=.6 and q[1]<=.25 else 'undecided'
            c=[round(float(np.corrcoef(I[m,'snap','forward'][w].ravel(),I[m,s,'forward'][w].ravel())[0,1]),2) for s in S[1:]]
            print(f'{n:9s} {m} share',[round(x,3) for x in f],'rev',[round(float((I[m,s,"reverse"][w]>=128).mean()),3) for s in S],'shape match blank/alone/slide',c,v[m])
        print(f'{n:9s} ->',v['v4'] if v['v4']==v['m4'] else f"undecided (v4 {v['v4']}, m4 {v['m4']})")
R=[]
for m in ('v4','m4'):
    row=[]
    for s in S:
        g=np.dstack([(np.clip((I[m,s,'forward']-60)/140,0,1)*255).astype('u1')]*3)[:,::-1].copy(); cv2.drawContours(g,cv2.findContours(T[:,::-1].astype('u1').copy(),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0],-1,(200,120,0),3)
        for b,a in B: cv2.rectangle(g,(W-1-b-90,a-90),(W-1-b+90,a+90),(0,200,255),4)
        row.append(cv2.copyMakeBorder(cv2.resize(g,(520,520),interpolation=cv2.INTER_AREA),4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255)))
    R.append(np.hstack(row))
h=np.zeros((34,R[0].shape[1],3),'u1')
for i,s in enumerate(('both sheets, moved to the face','facing sheet erased','our page erased','facing sheet swapped')): cv2.putText(h,s,(i*528+10,24),0,.75,(255,255,255),2)
cv2.imwrite(out,np.vstack([h]+R))
