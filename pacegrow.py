"""Grow a sheet-face surface outward in all directions from ONE seed point, one pace at a time, re-locking onto the face at every pace.
usage: pacegrow.py scroll volname outdir seedx seedy seedz cenx ceny halfwidth halfheight      (level-0 voxels; out = tifxyz + facelock_conf.npy)
env: STEP=4 (voxels per grid cell; meta scale = 1/STEP)  RAD=4 (face search half range along the normal, voxels)  GMIN=4 (min grey drop per voxel
     to count as a face, as facelock)  PEN=0.15 (cost per squared voxel away from the prediction)  WIN=4 (plane-fit window half size, grid cells)
     RES=1.2 (max rms misfit of the neighbours to their plane, voxels)  LAT=2 (side offset of the 3x3 profile bundle, voxels)
     MAXHOP=10 (how many cells a point may be extrapolated past the last found face)  PASSES=2 (re-lock passes at the end)  DEV=2.0 (a found face
     further than this from the surface its confident neighbours define is dropped, voxels)  NSIGN=0 (1/-1 forces the seed normal sign; 0 = toward centre)
     TEAR=1.75 (a grid edge longer than TEAR x STEP is a tear: its two cells are marked not confident)  THREADS=3 (chunk reads)
Method: the grid (rows ~ along the scroll axis, columns ~ round the wrap) is filled as a front. A new cell is predicted from the already placed
cells in a (2 WIN+1)^2 window: weighted affine fit (found faces weigh 1, extrapolated cells 0.15), tangent steps forced to STEP so the grid does
not stretch. The raw scan is sampled along the fitted normal (+ = the seed's toward-centre side, carried by continuity, not re-derived) on a
3x3 bundle of profiles; the face is facelock's: strongest grey drop going + with air just beyond, within +-RAD of the prediction. A cell is
confident only if a drop stronger than GMIN is found strictly inside the search range and its neighbours agree on one plane (rms < RES); else
it is placed on the prediction and marked not confident. The front always takes the cells with the most confident support first, so doubtful
patches are entered last and from all sides. At the end every cell is re-predicted from BOTH sides and re-locked; faces that disagree with the
confident surface around them are dropped."""
import sys, os, json, time, numpy as np, tifffile
E = lambda k, d: float(os.environ.get(k, d)); THREADS = int(E('THREADS', 3))
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(_k, str(THREADS))
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
from vol import Vol

class Lazy:
    """Trilinear sampling of level 0 at arbitrary xyz, fetching 128^3 chunks on demand (disk cache is vol.py's)."""
    def __init__(s, scroll, vname):
        s.V = Vol(scroll, vname); sh = s.V.shape(0); s.sh = sh; s.n = [(d + 127) // 128 for d in sh]
        s.tab = np.full(s.n, -1, np.int32); s.pool = np.zeros((64, 128, 128, 128), np.uint8); s.used = 1      # slot 0 = empty chunk
    def need(s, cz, cy, cx):
        miss = s.tab[cz, cy, cx] < 0
        if not miss.any(): return
        key = np.unique(np.stack([cz[miss], cy[miss], cx[miss]], 1), axis=0)
        with ThreadPoolExecutor(THREADS) as ex: data = list(ex.map(lambda c: s.V.chunk(0, int(c[0]), int(c[1]), int(c[2])), key))
        for c, d in zip(key, data):
            if d is None: s.tab[c[0], c[1], c[2]] = 0; continue
            if s.used == len(s.pool): s.pool = np.concatenate([s.pool, np.zeros_like(s.pool)])
            s.pool[s.used] = d; s.tab[c[0], c[1], c[2]] = s.used; s.used += 1
    def __call__(s, Q):
        """Q (..., 3) xyz -> float32 grey, 0 outside the volume."""
        q = Q.reshape(-1, 3); lim = np.array([s.sh[2], s.sh[1], s.sh[0]]) - 2.0; inb = ((q >= 0) & (q <= lim)).all(1)
        q = np.clip(q, 0, lim); b = np.floor(q).astype(np.int64); f = (q - b).astype(np.float32); out = np.zeros(len(q), np.float32)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    x, y, z = b[:, 0] + dx, b[:, 1] + dy, b[:, 2] + dz; cz, cy, cx = z >> 7, y >> 7, x >> 7
                    s.need(cz, cy, cx)
                    v = s.pool[s.tab[cz, cy, cx], z & 127, y & 127, x & 127]
                    out += v * ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2]))
        return (out * inb).reshape(Q.shape[:-1])

def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

def find_face(S, c, n, tu, tv, RAD, GMIN, PEN, LAT):
    """c (M,3) predicted points, n unit normals, tu/tv unit tangents. Returns offset along n (sub-voxel), found (bool), grey slope at the face."""
    ks = np.arange(-RAD - 8, RAD + 9); KI = np.where(np.abs(ks) <= RAD)[0]; M = len(c)
    lat = [(a, b) for a in (-LAT, 0, LAT) for b in (-LAT, 0, LAT)]
    Q = np.stack([c[:, None, :] + a * tu[:, None, :] + b * tv[:, None, :] + n[:, None, :] * ks[None, :, None] for a, b in lat], 1)   # (M, 9, K, 3)
    prof = ndi.gaussian_filter1d(S(Q), 1.2, axis=2); G = np.gradient(prof, axis=2)
    ahead = np.stack([np.roll(prof, -j, axis=2) for j in range(2, 7)]).min(0)
    C = (G + 0.15 * np.maximum(ahead - 70, 0)).mean(1); Gm = G.mean(1)                    # facelock's cost, averaged over the bundle
    Cs = C[:, KI] + PEN * ks[KI][None, :] ** 2; j = Cs.argmin(1); k = KI[j]; i = np.arange(M)
    g = Gm[i, k]; edge = (j == 0) | (j == len(KI) - 1)
    agree = (G[i, :, k] < -GMIN * 0.5).mean(1)                                            # share of the 9 profiles that see the drop at this depth
    c_m, c_0, c_p = C[i, k - 1], C[i, k], C[i, k + 1]; den = c_m - 2 * c_0 + c_p
    sub = np.clip(np.where(np.abs(den) > 1e-6, 0.5 * (c_m - c_p) / np.where(np.abs(den) > 1e-6, den, 1), 0), -0.5, 0.5)
    return ks[k] + sub, (g < -GMIN) & ~edge & (agree >= 0.6), g

def main():
    scroll, vname, out = sys.argv[1:4]; seed = np.array(sys.argv[4:7], float); cen = np.array(sys.argv[7:9], float); hw, hh = float(sys.argv[9]), float(sys.argv[10])
    STEP, RAD, GMIN, PEN, WIN, RES = E('STEP', 4), int(E('RAD', 4)), E('GMIN', 4), E('PEN', 0.15), int(E('WIN', 4)), E('RES', 1.2)
    LAT, MAXHOP, PASSES, DEV, NSIGN = E('LAT', 2), int(E('MAXHOP', 10)), int(E('PASSES', 2)), E('DEV', 2.0), int(E('NSIGN', 0)); TEAR = E('TEAR', 1.75)
    S = Lazy(scroll, vname); t0 = time.time()
    hi_, wi_ = int(round(hh / STEP)), int(round(hw / STEP)); H, W = 2 * hi_ + 1, 2 * wi_ + 1
    P = np.zeros((H, W, 3)); Nn = np.zeros((H, W, 3)); TU = np.zeros((H, W, 3)); TV = np.zeros((H, W, 3))
    st = np.zeros((H, W), np.int8)                      # 0 empty, 1 face found, 2 placed on the prediction (not confident)
    hop = np.zeros((H, W), np.int32)                    # cells since the last found face
    # ---- seed frame: principal axis of the grey gradient around the seed, + = toward the scroll centre
    r = 14; g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1].astype(float); Qs = seed + np.stack([g[2], g[1], g[0]], -1)        # index order z, y, x
    B = ndi.gaussian_filter(S(Qs), 1.5); gz, gy, gx = np.gradient(B); wgt = np.exp(-(g ** 2).sum(0) / (2 * 5.0 ** 2))
    gv = np.stack([gx, gy, gz], -1).reshape(-1, 3); T = (gv[:, :, None] * gv[:, None, :] * wgt.reshape(-1, 1, 1)).sum(0)
    n0 = np.linalg.eigh(T)[1][:, -1]; toc = np.append(cen - seed[:2], 0.0)
    if (n0 * toc).sum() < 0: n0 = -n0
    if NSIGN: n0 = n0 * NSIGN
    zax = np.array([0, 0, 1.0]); tu0 = unit(np.cross(zax, n0)) if abs(n0[2]) < 0.95 else unit(np.cross(np.array([0, 1.0, 0]), n0)); tv0 = unit(np.cross(n0, tu0))
    if tv0[2] < 0: tv0, tu0 = -tv0, -tu0                # rows run toward larger z
    off, fnd, gs = find_face(S, seed[None], n0[None], tu0[None], tv0[None], max(RAD, 6), GMIN, PEN, LAT)
    print(f'seed {seed.round(1)}  normal {n0.round(3)} (toward-centre cos {float((n0 * unit(toc)).sum()):+.2f})  face at {off[0]:+.2f} along it, found={bool(fnd[0])}, slope {gs[0]:.1f}', flush=True)
    if not fnd[0]: print('WARNING: no face within reach of the seed; growing from the seed as given')
    p0 = seed + n0 * (off[0] if fnd[0] else 0.0)
    for di in (-1, 0, 1):                               # 3x3 start patch on the seed plane, each cell locked on its own
        for dj in (-1, 0, 1):
            c = p0 + STEP * (di * tv0 + dj * tu0); o, f, _ = find_face(S, c[None], n0[None], tu0[None], tv0[None], RAD, GMIN, PEN, LAT)
            i, j = hi_ + di, wi_ + dj; P[i, j] = c + n0 * (o[0] if f[0] else 0.0); st[i, j] = 1 if f[0] else 2; Nn[i, j], TU[i, j], TV[i, j] = n0, tu0, tv0
    st[hi_, wi_] = 1
    dI, dJ = np.mgrid[-WIN:WIN + 1, -WIN:WIN + 1]; dI, dJ = dI.ravel(), dJ.ravel(); keep = (dI != 0) | (dJ != 0); dI, dJ = dI[keep], dJ[keep]; K = len(dI)

    def predict(ci, cj, two_sided=False):
        """Affine fit of the placed cells around each (ci, cj). Returns point, n, tu, tv, rms misfit, confident weight."""
        ii = ci[:, None] + dI[None, :]; jj = cj[:, None] + dJ[None, :]; inb = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W); ii = np.clip(ii, 0, H - 1); jj = np.clip(jj, 0, W - 1)
        s = st[ii, jj] * inb; w = np.where(s == 1, 1.0, np.where(s == 2, 0.15, 0.0)) * np.exp(-(dI ** 2 + dJ ** 2)[None, :] / (2 * (WIN * 0.7) ** 2))
        ws = np.maximum(w.sum(1), 1e-9); Pw = P[ii, jj]; org = (Pw * w[..., None]).sum(1) / ws[:, None]; Pc = Pw - org[:, None, :]
        a0 = unit((TU[ii, jj] * w[..., None]).sum(1)) * STEP; b0 = unit((TV[ii, jj] * w[..., None]).sum(1)) * STEP; n_prev = unit((Nn[ii, jj] * w[..., None]).sum(1))
        F = np.stack([np.ones_like(w), dJ[None, :] * np.ones_like(w), dI[None, :] * np.ones_like(w)], -1)       # neighbour position = c + dJ*a + dI*b
        A = np.einsum('mk,mkp,mkq->mpq', w, F, F); Bm = np.einsum('mk,mkp,mkx->mpx', w, F, Pc); lam = 0.5 * ws
        A[:, 1, 1] += lam; A[:, 2, 2] += lam; A[:, 0, 0] += 1e-9; Bm[:, 1] += lam[:, None] * a0; Bm[:, 2] += lam[:, None] * b0
        X = np.linalg.solve(A, Bm); c_fit, a, b = X[:, 0] + org, X[:, 1], X[:, 2]
        n = unit(np.cross(a, b)); n = np.where(((n * n_prev).sum(1) < 0)[:, None], -n, n)
        tu = unit(a - n * (a * n).sum(1, keepdims=True)); tv = unit(np.cross(n, tu)); tv = np.where(((tv * b).sum(1) < 0)[:, None], -tv, tv)
        res = Pc - (X[:, 0][:, None, :] + dJ[None, :, None] * a[:, None, :] + dI[None, :, None] * b[:, None, :]); wc = np.where(s == 1, w, 0.0)
        rms = np.sqrt((wc * ((res * n[:, None, :]).sum(-1)) ** 2).sum(1) / np.maximum(wc.sum(1), 1e-9))
        # tangential place: neighbours stepped with unit-length tangents (no stretch); normal place: the fit
        c_iso = ((Pw - STEP * (dJ[None, :, None] * tu[:, None, :] + dI[None, :, None] * tv[:, None, :])) * w[..., None]).sum(1) / ws[:, None]
        c = c_iso + n * ((c_fit - c_iso) * n).sum(1, keepdims=True)
        if two_sided: c = P[ci, cj] + n * ((c_fit - P[ci, cj]) * n).sum(1, keepdims=True)                       # keep the cell where it is in the sheet, move only across
        return c, n, tu, tv, rms, wc.sum(1)

    box = np.ones((2 * WIN + 1, 2 * WIN + 1)); n8 = np.ones((3, 3)); wave = 0; tiers = [0.45, 0.3, 0.18, 0.08, 0.0]; full = np.exp(-(dI ** 2 + dJ ** 2) / (2 * (WIN * 0.7) ** 2)).sum()
    gk = np.exp(-(np.mgrid[-WIN:WIN + 1, -WIN:WIN + 1] ** 2).sum(0) / (2 * (WIN * 0.7) ** 2))
    while True:
        placed = st > 0; cand = (~placed) & (ndi.convolve(placed.astype(np.uint8), n8, mode='constant') > 0)
        hmin = ndi.minimum_filter(np.where(placed, hop, 10 ** 6), 3, mode='constant', cval=10 ** 6)                # fewest hops among the 8 neighbours
        cand &= hmin < MAXHOP
        if not cand.any(): break
        sup = ndi.convolve((st == 1).astype(float), gk, mode='constant') / full                                   # confident support, 0..1 (about 0.5 on a straight front)
        for t in tiers:
            sel = cand & (sup >= t)
            if sel.any(): break
        ci, cj = np.where(sel); c, n, tu, tv, rms, wc = predict(ci, cj)
        off, fnd, gs = find_face(S, c, n, tu, tv, RAD, GMIN, PEN, LAT)
        good = fnd & (rms < RES) & (wc > 0.5)
        P[ci, cj] = c + n * np.where(good, off, 0.0)[:, None]; Nn[ci, cj], TU[ci, cj], TV[ci, cj] = n, tu, tv
        st[ci, cj] = np.where(good, 1, 2); hop[ci, cj] = np.where(good, 0, hmin[ci, cj] + 1); wave += 1
        if wave % 50 == 0: print(f'  wave {wave}: placed {int((st > 0).sum())} / {H * W}, confident {float((st == 1).sum() / max((st > 0).sum(), 1)):.2f}, chunks {S.used - 1}, {time.time() - t0:.0f}s', flush=True)
    print(f'front done: {wave} waves, placed {(st > 0).mean():.2f} of the grid, confident {(st == 1).sum() / max((st > 0).sum(), 1):.2f} of the placed, {time.time() - t0:.0f}s', flush=True)
    # ---- re-lock passes: predict every cell from both sides, drop faces that disagree with their surroundings, retry the unconfident
    for it in range(PASSES):
        ci, cj = np.where(st > 0); nd = nr = ng = 0
        for a in range(0, len(ci), 20000):
            i, j = ci[a:a + 20000], cj[a:a + 20000]; c, n, tu, tv, rms, wc = predict(i, j, two_sided=True)
            was = st[i, j] == 1; dev = ((P[i, j] - c) * n).sum(1); sup_ok = wc > 2.0
            drop = was & sup_ok & (np.abs(dev) > DEV)                                                              # a found face off the surface its neighbours define
            off, fnd, gs = find_face(S, c, n, tu, tv, RAD, GMIN, PEN, LAT)
            gain = ~was & sup_ok & fnd & (rms < RES) & (np.abs(off) < DEV)
            newP = np.where(gain[:, None], c + n * off[:, None], np.where((~was & sup_ok)[:, None] | drop[:, None], c, P[i, j]))
            nd += int(drop.sum()); ng += int(gain.sum()); nr += int((~was & sup_ok & ~gain).sum())
            P[i, j] = newP; st[i, j] = np.where(drop, 2, np.where(gain, 1, st[i, j])); Nn[i, j], TU[i, j], TV[i, j] = n, tu, tv
        print(f're-lock pass {it + 1}: dropped {nd}, gained {ng}, re-interpolated {nr}', flush=True)
    # ---- tears: two fronts that met on different lamellae leave a jump between grid neighbours; both sides lose their confidence
    Pn = np.where((st > 0)[..., None], P, np.nan); tear = np.zeros((H, W), bool)
    with np.errstate(invalid='ignore'):
        e = np.linalg.norm(np.diff(Pn, axis=1), axis=-1) > TEAR * STEP; tear[:, :-1] |= e; tear[:, 1:] |= e
        e2 = np.linalg.norm(np.diff(Pn, axis=0), axis=-1) > TEAR * STEP; tear[:-1] |= e2; tear[1:] |= e2
    print(f'tears: {int(e.sum() + e2.sum())} grid edges longer than {TEAR} x STEP ({(e.sum() + e2.sum()) / max(e.size + e2.size, 1):.4f} of all edges); {int((tear & (st == 1)).sum())} confident cells on them demoted')
    st[tear & (st == 1)] = 2
    # ---- write
    ok = st > 0; conf = st == 1; os.makedirs(out, exist_ok=True)
    for i, nm in enumerate('xyz'): tifffile.imwrite(f'{out}/{nm}.tif', np.where(ok, P[..., i], -1).astype(np.float32))
    nm = os.path.basename(os.path.normpath(out))
    json.dump({'uuid': nm, 'name': nm, 'type': 'seg', 'format': 'tifxyz', 'scale': [1.0 / STEP, 1.0 / STEP], 'scroll_source': scroll, 'volume': vname,
               'pacegrow': {'seed': seed.tolist(), 'seed_cell': [hi_, wi_], 'centre': cen.tolist(), 'half_width': hw, 'half_height': hh, 'step': STEP,
                            'RAD': RAD, 'GMIN': GMIN, 'PEN': PEN, 'WIN': WIN, 'RES': RES, 'MAXHOP': MAXHOP, 'PASSES': PASSES, 'DEV': DEV}}, open(f'{out}/meta.json', 'w'))
    np.save(f'{out}/facelock_conf.npy', conf); np.save(f'{out}/pace_state.npy', st)
    ii, jj = np.mgrid[0:H, 0:W]; dist = np.hypot(ii - hi_, jj - wi_) * STEP
    print(f'pacegrow: grid {H} x {W}; placed {ok.mean():.2f} of the grid; confident {conf.mean():.2f} of the grid, {conf.sum() / max(ok.sum(), 1):.2f} of the placed; {time.time() - t0:.0f}s')
    print('by distance ring from the seed (voxels): ring  cells  placed  confident(of cells)')
    for a in range(0, int(dist.max()) + 1, 100):
        m = (dist >= a) & (dist < a + 100)
        if m.any(): print(f'  {a:4d}-{a + 100:<4d} {int(m.sum()):6d}  {ok[m].mean():.2f}  {conf[m].mean():.2f}')

if __name__ == '__main__': main()
