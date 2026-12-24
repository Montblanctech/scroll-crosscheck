"""Score a pacegrow tifxyz against a reference tifxyz surface, overall and by distance ring from the seed.
usage: pacescore.py tifxyz_dir [ring=100] [png]     Needs env REFERENCE = the reference folder. Test: nearest distance to the reference surface, only points that project onto
it: lateral < 4, columns in3 / in6 = fraction within 3 / 6 voxels. Also split by facelock_conf. png = map of the distance (optional).
env REGION=tifxyz_dir[,dir..]: also score only the part of the surface lying over the same reference nodes as that reference surface (its footprint on
the reference mesh, grown by 2 nodes), so two tools are compared on the same piece of sheet whichever wrap each one is on."""
import os
import sys, json, numpy as np, tifffile, cv2
from scipy.spatial import cKDTree
d = os.environ['REFERENCE']      # folder of the reference tifxyz surface
x, y, z = (tifffile.imread(f'{d}/{n}.tif') for n in 'xyz'); sc = json.load(open(d + '/meta.json'))['scale'][0]; up = max(1, int(round(1 / sc / 2)))
bad = (x <= 0).astype(np.uint8); x, y, z = (cv2.resize(q, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR) for q in (x, y, z)); m = cv2.resize(bad, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR) == 0
W = np.stack([x, y, z], -1).astype(np.float64); Nw = np.cross(np.gradient(W, axis=1), np.gradient(W, axis=0)); Nw /= np.maximum(np.linalg.norm(Nw, axis=-1, keepdims=True), 1e-9)
pts = W[m]; nrm = Nw[m]; t3 = cKDTree(pts)
o = sys.argv[1]; ring = float(sys.argv[2]) if len(sys.argv) > 2 else 100
q = np.stack([tifffile.imread(f'{o}/{n}.tif') for n in 'xyz'], -1).astype(np.float64); ok = q[..., 0] > 0; conf = np.load(f'{o}/facelock_conf.npy')
mj = json.load(open(f'{o}/meta.json')); si, sj = mj['pacegrow']['seed_cell']; step = mj['pacegrow']['step']
ii, jj = np.mgrid[0:q.shape[0], 0:q.shape[1]]; dist = np.hypot(ii - si, jj - sj) * step
dd = np.full(ok.shape, np.nan); on = np.zeros(ok.shape, bool); D, i = t3.query(q[ok]); s = ((q[ok] - pts[i]) * nrm[i]).sum(1)
dd[ok] = D; on[ok] = np.sqrt(np.maximum(D ** 2 - s ** 2, 0)) < 4
def line(name, mk):
    mk = mk & on; n = int(mk.sum())
    return f'{name:22s} {n:7d}  ' + (f'{(dd[mk] < 3).mean():.2f}  {(dd[mk] < 6).mean():.2f}  {np.median(dd[mk]):6.1f}' if n else '   -     -       -')
print(f'{o}: grid {ok.shape}, placed {ok.mean():.2f}, confident {conf.mean():.2f}, over the reference {on.sum() / max(ok.sum(), 1):.2f} of the placed')
print(f'{"":22s}       n  in3   in6   median d'); print(line('all placed', ok)); print(line('confident only', conf)); print(line('not confident', ok & ~conf))
print('by distance from the seed (all placed | confident only):')
for a in np.arange(0, np.nanmax(dist) + 1, ring):
    mk = (dist >= a) & (dist < a + ring)
    if (mk & on).any(): print(line(f'  {int(a):4d}-{int(a + ring):<4d}', mk & ok), ' | ', line('', mk & conf)[22:], f'  conf frac {conf[mk].mean():.2f}')
if len(sys.argv) > 3:
    v = np.clip(np.nan_to_num(dd, nan=30), 0, 30); im = np.zeros(ok.shape + (3,), np.uint8)
    im[..., 1] = np.where(v < 3, 220, np.where(v < 6, 150, 0)); im[..., 2] = np.where(v >= 6, np.clip(60 + v * 6, 0, 255), 0); im[~on] = (90, 90, 90); im[~ok] = 0
    im[~conf & ok] = im[~conf & ok] // 2 + np.array([60, 0, 0], np.uint8); cv2.circle(im, (sj, si), 4, (255, 255, 255), 1); cv2.imwrite(sys.argv[3], im[::-1])

for ref in [r for r in os.environ.get('REGION', '').split(',') if r]:
    from scipy import ndimage as ndi
    rq = np.stack([tifffile.imread(f'{ref}/{n}.tif') for n in 'xyz'], -1).astype(np.float64); rok = rq[..., 0] > 0; rD, ri = t3.query(rq[rok]); rs = ((rq[rok] - pts[ri]) * nrm[ri]).sum(1)
    ron = np.sqrt(np.maximum(rD ** 2 - rs ** 2, 0)) < 4; foot = np.zeros(m.shape, bool); fi = np.flatnonzero(m)[ri[ron]]; foot.flat[fi] = True; foot = ndi.binary_dilation(foot, iterations=2)
    mine = np.zeros(ok.shape, bool); mine[ok] = foot.flat[np.flatnonzero(m)[i]]
    print(f'region of {ref}:  reference itself in3 {(rD[ron] < 3).mean():.2f} in6 {(rD[ron] < 6).mean():.2f} (n {int(ron.sum())})'); print(line('  this surface, all', mine & ok)); print(line('  this surface, conf', mine & conf))
