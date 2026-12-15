#!/usr/bin/env python3
"""Offline check of tasks/plus_geo.py on the Plus demos of every task (no simulator, no ground truth).

For each task demo episode a few frames are sampled (first and last video frame, first, middle and last execution
frame, plus `--extra` evenly spaced ones); both cameras are detected. Writes <out>/geo_<Task>.jpg sheets (front and
wrist overlays with object numbers, colour names and kinds) and <out>/geo_eval.json (counts, timing, exceptions).

Usage: geo_eval.py --out DIR [--extra 2] [--glob '<dev dir>/demos/h5/*.h5']
(default glob: $COMPASS_DEMO_GLOB, else the demos of this checkout's own dev dir, <dev dir>/demos/h5/*.h5)
"""
import argparse, glob, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import h5py
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
DEMO_GLOB = os.environ.get('COMPASS_DEMO_GLOB', str(Path(__file__).resolve().parents[5] / 'demos' / 'h5' / '*.h5'))
from tasks import plus_geo as pg


def sample(e, extra):
    n = len([k for k in e.keys() if k.startswith('timestep')])
    vid = np.array([bool(e[f'timestep_{t}/info/is_video_demo'][()]) for t in range(n)])
    nv = int(vid.sum())
    picks = {0, max(0, nv - 1), nv, nv + (n - nv) // 2, n - 1}
    picks |= set(np.linspace(0, n - 1, extra + 2).astype(int)[1:-1].tolist())
    return sorted(p for p in picks if 0 <= p < n), nv, n


def tile(fr, sc, scale=2):
    im = pg.draw_candidates(fr.rgb, sc.objects, scale=scale)
    d = ImageDraw.Draw(im)
    for o in sc.objects:
        d.text((o.bbox[0] * scale, o.bbox[3] * scale + scale + 1), (o.colour['name'][:3] + ('' if o.kind == 'object' else '/' + o.kind[0])), fill=(0, 255, 255))
    for o in sc.dropped:
        u0, v0, u1, v1 = [x * scale for x in o.bbox]
        d.rectangle([u0, v0, u1, v1], outline=(255, 0, 0), width=1)
    if sc.robot is not None:
        a = np.asarray(im).copy()
        rm = np.kron(sc.robot, np.ones((scale, scale), dtype=bool))
        a[rm] = (0.6 * a[rm] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 120, 12], fill=(0, 0, 0))
    d.text((2, 0), f'{sc.cam} t{sc.step} n={len(sc.objects)}', fill=(255, 255, 255))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', default='')
    ap.add_argument('--extra', type=int, default=1)
    ap.add_argument('--glob', default=DEMO_GLOB)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    want = set(filter(None, a.tasks.split(',')))
    res, exc, times = {}, 0, []
    for path in sorted(glob.glob(a.glob)):
        task = os.path.basename(path)[len('record_dataset_'):-3]
        if want and task not in want:
            continue
        f = h5py.File(path, 'r')
        rows = []
        for ep in sorted(f.keys()):
            e = f[ep]
            picks, nv, n = sample(e, a.extra)
            row = []
            for t in picks:
                g = e[f'timestep_{t}']
                for cam in ('front', 'wrist'):
                    try:
                        fr = pg.frame_from_h5(g, cam, step=t)
                        t0 = time.time()
                        sc = pg.detect(fr)
                        times.append(time.time() - t0)
                        res.setdefault(task, []).append(dict(ep=ep, t=t, video=t < nv, cam=cam, n=len(sc.objects),
                                                            dropped=len(sc.dropped), warnings=sc.warnings,
                                                            objs=sc.summary()['objects']))
                        row.append(tile(fr, sc))
                    except Exception:
                        exc += 1
                        traceback.print_exc()
            rows.append(row)
        W = max(len(r) for r in rows)
        sheet = Image.new('RGB', (W * 512, len(rows) * 512), 'black')
        for i, r in enumerate(rows):
            for j, im in enumerate(r):
                sheet.paste(im, (j * 512, i * 512))
        sheet.save(f'{a.out}/geo_{task}.jpg', quality=85)
        print(task, [(r['ep'][-1], r['t'], r['cam'][0], r['n']) for r in res[task]], flush=True)
    json.dump(dict(results=res, exceptions=exc, ms_median=1000 * float(np.median(times)) if times else 0,
                   ms_p90=1000 * float(np.quantile(times, 0.9)) if times else 0), open(f'{a.out}/geo_eval.json', 'w'), indent=0)
    print('exceptions', exc, 'ms median', round(1000 * float(np.median(times)), 1), 'p90', round(1000 * float(np.quantile(times, 0.9)), 1))


if __name__ == '__main__':
    main()
