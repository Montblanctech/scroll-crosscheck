"""Keep only the parts of a traced surface that a second, unlike tracer also found.

usage: crosscheck.py A B OUT [--within 6] [--shift-a X Y Z] [--shift-b X Y Z] [--reference REF] [--png map.png]

A, B       tifxyz folders (x.tif, y.tif, z.tif, meta.json) traced from the same start by two different tools.
OUT        new tifxyz folder: a copy of A with every grid point removed (set to -1) that B does not come close to,
           plus agree.tif (255 = kept, 0 = dropped).
--within   how close B has to come, in full-resolution voxels.
--shift-*  added to the coordinates of A or B, for a surface traced in a cropped volume (crop origin, x y z).
--reference  a surface you trust: also print how much of A is right before and after. Right = within 6 voxels of it, after removing
             one constant offset along its normal (tools may follow different faces of the same sheet)..

The test is one-way and per point: distance from each point of A to the nearest point of B, both resampled to 4 voxels or finer.
Two tracers can be wrong together, most easily where wraps are pressed flat. Agreement is a filter, not a proof."""
import argparse, json, os
import cv2, numpy as np, tifffile
from scipy.spatial import cKDTree


def load(folder, shift, spacing=4):
    """Return (grid as saved, valid mask, dense points, dense valid mask, dense cell area in voxels squared)."""
    grid = np.stack([tifffile.imread(f'{folder}/{n}.tif') for n in 'xyz'], -1).astype(np.float64)
    valid = (grid > 0).all(-1)
    if not valid.any():
        raise SystemExit(f'{folder}: no valid points')
    grid[valid] += shift
    step = 1 / json.load(open(f'{folder}/meta.json'))['scale'][0]
    f = max(1, int(np.ceil(step / spacing - 1e-6)))
    h, w = valid.shape
    if f == 1:
        dense, ok = grid, valid
    else:                                                   # bilinear on the node lattice, only inside fully valid cells
        gi, gj = (np.mgrid[0:(h - 1) * f + 1, 0:(w - 1) * f + 1] / f).astype(np.float32)
        remap = lambda a: cv2.remap(a.astype(np.float32), gj, gi, cv2.INTER_LINEAR)
        ok = remap(~valid) < 1e-6
        base = grid[valid].mean(0)
        dense = np.stack([remap(np.where(valid, grid[..., k] - base[k], 0)) for k in range(3)], -1) + base
    g = np.where(ok[..., None], dense, np.nan)
    area = np.linalg.norm(np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1)), axis=-1)
    return grid, valid, dense, ok, np.nan_to_num(area, nan=(step / f) ** 2) * ok


def near(points, tree, within):
    return np.isfinite(tree.query(points, distance_upper_bound=within)[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('a'); p.add_argument('b'); p.add_argument('out')
    p.add_argument('--within', type=float, default=6)
    p.add_argument('--shift-a', type=float, nargs=3, default=(0, 0, 0)); p.add_argument('--shift-b', type=float, nargs=3, default=(0, 0, 0))
    p.add_argument('--reference'); p.add_argument('--png')
    o = p.parse_args()
    if os.path.exists(o.out):
        raise SystemExit(f'{o.out} already exists')
    grid, valid, A, okA, area = load(o.a, o.shift_a)
    B = load(o.b, o.shift_b); tree = cKDTree(B[2][B[3]])
    dense_keep = np.zeros(okA.shape, bool); dense_keep[okA] = near(A[okA], tree, o.within)
    print(f'kept {area[dense_keep].sum() / area[okA].sum():.0%} of the surface (within {o.within:g} voxels of the other one)')
    keep = np.zeros(valid.shape, bool); keep[valid] = near(grid[valid], tree, o.within)
    os.makedirs(o.out)
    for k, n in enumerate('xyz'):
        tifffile.imwrite(f'{o.out}/{n}.tif', np.where(keep, grid[..., k], -1).astype(np.float32))
    tifffile.imwrite(f'{o.out}/agree.tif', keep.astype(np.uint8) * 255)
    meta = json.load(open(f'{o.a}/meta.json')); meta.pop('bbox', None)
    meta['crosscheck'] = {'within': o.within}
    json.dump(meta, open(f'{o.out}/meta.json', 'w'), indent=1)
    if not o.reference:
        return
    R = load(o.reference, (0, 0, 0), 2); q = R[2]; okR = R[3]
    n = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    d, i = cKDTree(q[okR]).query(A[okA])
    s = ((A[okA] - q[okR][i]) * n[okR][i]).sum(1); side = np.sqrt(np.maximum(d ** 2 - s ** 2, 0))
    on = side < 4                                           # the point lies over the reference, not past its edge
    if not (on & (d < 6)).any():
        raise SystemExit('the surface never comes within 6 voxels of the reference')
    right = np.hypot(side, s - np.median(s[on & (d < 6)])) < 6
    a, k = area[okA], dense_keep[okA]; share = lambda m: a[m & right].sum() / max(a[m].sum(), 1e-9)
    print(f'right before {share(on):.0%}   right after {share(on & k):.0%}   right in the dropped part {share(on & ~k):.0%}')
    print(f'wrong area removed {a[on & ~k & ~right].sum() / max(a[on & ~right].sum(), 1e-9):.0%}   right area lost {a[on & ~k & right].sum() / max(a[on & right].sum(), 1e-9):.0%}')
    if o.png:                                               # blue = right, orange = wrong, grey = not over the reference; right half: after
        c = np.zeros(okA.shape + (3,), np.uint8) + 255; col = np.where(right[:, None], (178, 114, 0), (0, 94, 213)); col[~on] = (190, 190, 190); c[okA] = col
        after = c.copy(); after[okA & ~dense_keep] = 235
        cv2.imwrite(o.png, np.concatenate([c, np.full((c.shape[0], 12, 3), 255, np.uint8), after], 1)[::-1])


if __name__ == '__main__':
    main()
