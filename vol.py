"""Chunk access to an open-data scroll volume with a disk cache."""
import os, json, time, numpy as np, requests
from concurrent.futures import ThreadPoolExecutor
ROOT = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'; CACHE = os.environ.get('SCROLL_CACHE', 'cache')
class Vol:
    def __init__(s, scroll, vol): s.scroll, s.U, s.sh, s.ses = scroll, f'{ROOT}/{scroll}/volumes/{vol}', {}, requests.Session()
    def shape(s, lv):
        if lv not in s.sh: s.sh[lv] = json.loads(s.ses.get(f'{s.U}/{lv}/.zarray').text)['shape']
        return s.sh[lv]
    def chunk(s, lv, z, y, x):
        p = f'{CACHE}/{s.scroll}/{lv}/{z}_{y}_{x}.bin'
        if os.path.exists(p): b = open(p, 'rb').read()
        else:
            for k in range(5):
                try:
                    r = requests.get(f'{s.U}/{lv}/{z}/{y}/{x}', timeout=120)
                    if r.status_code in (200, 403, 404): b = r.content if r.status_code == 200 else b''; break    # a missing chunk is empty (masked) by the zarr convention
                except requests.RequestException: pass
                time.sleep(2 ** k)
            else: raise OSError(f'chunk {lv}/{z}/{y}/{x} could not be fetched')      # never cache a failed download as an empty chunk
            os.makedirs(os.path.dirname(p), exist_ok=True); open(p + '.part', 'wb').write(b); os.replace(p + '.part', p)
        return np.frombuffer(b, np.uint8).reshape(128, 128, 128) if len(b) == 128 ** 3 else None
    def block(s, lv, z0, z1, y0, y1, x0, x1):                      # voxel bounds at that level, any alignment
        A = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8); cs = [(z, y, x) for z in range(z0 // 128, (z1 - 1) // 128 + 1) for y in range(y0 // 128, (y1 - 1) // 128 + 1) for x in range(x0 // 128, (x1 - 1) // 128 + 1)]
        def put(c):
            z, y, x = c; d = s.chunk(lv, z, y, x)
            if d is None: return
            a = [max(z * 128, z0), max(y * 128, y0), max(x * 128, x0)]; b = [min(z * 128 + 128, z1), min(y * 128 + 128, y1), min(x * 128 + 128, x1)]
            A[a[0]-z0:b[0]-z0, a[1]-y0:b[1]-y0, a[2]-x0:b[2]-x0] = d[a[0]-z*128:b[0]-z*128, a[1]-y*128:b[1]-y*128, a[2]-x*128:b[2]-x*128]
        with ThreadPoolExecutor(16) as ex: list(ex.map(put, cs))
        return A
