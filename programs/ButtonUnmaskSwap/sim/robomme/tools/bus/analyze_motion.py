import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_ButtonUnmaskSwap.h5")
f = h5py.File(H5_PATH, "r")

for ep in sorted(f.keys()):
    g = f[ep]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n = len(ts)
    print(f"\n================ {ep} (len={n}) ================", flush=True)
    for t in [0, 9, 10, 20]:
        ff = pg.frame_from_h5(g[ts[t]], "front", step=t)
        fw = pg.frame_from_h5(g[ts[t]], "wrist", step=t)
        sf = pg.detect(ff)
        sw = pg.detect(fw)
        sb = pg.detect_views([ff, fw])
        dtall = [(round(o.xy[0], 3), round(o.xy[1], 3), round(o.top, 3)) for o in sf.dropped if o.kind == "tall"]
        print(f"  t={t:2d}: front={len(sf.objects)} wrist={len(sw.objects)} both={len(sb.objects)} | dropped_tall_front={dtall}", flush=True)
        if t in (0, 10):
            print(f"    BOTH t={t} objects:", flush=True)
            for o in sb.objects:
                cn = o.colour["name"]
                print(f"      id={o.id:2d} col={cn:7s} top={o.top:.3f} area={o.area*1e4:5.1f} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f})", flush=True)

    prev = None
    moving_ranges = []
    cur_start = None
    max_sp = 0.0
    speeds = []
    for t in range(10, n, 4):
        ff = pg.frame_from_h5(g[ts[t]], "front", step=t)
        fw = pg.frame_from_h5(g[ts[t]], "wrist", step=t)
        sb = pg.detect_views([ff, fw])
        eef = g[ts[t]]["obs/eef_state"][()][:3]
        bins = [np.asarray(o.xy) for o in sb.objects if o.top >= 0.055]
        free_bins = [b for b in bins if not (eef[2] < 0.18 and np.linalg.norm(b - eef[:2]) < 0.08)]
        if prev is not None and free_bins and prev:
            ds = [min(np.linalg.norm(b - pb) for pb in prev) for b in free_bins]
            valid = [d for d in ds if d < 0.14]
            sp = (max(valid) / 0.20) if valid else 0.0
            speeds.append((t, round(sp, 3), len(bins)))
            if sp > max_sp:
                max_sp = sp
            if sp > 0.025:
                if cur_start is None:
                    cur_start = t
            else:
                if cur_start is not None:
                    moving_ranges.append((cur_start, t - 4))
                    cur_start = None
        prev = free_bins
    if cur_start is not None:
        moving_ranges.append((cur_start, n - 1))
    print(f"  free-bin motion: max_speed={max_sp:.3f} m/s, moving_ranges={moving_ranges}", flush=True)
    prof = [(t, sp, nb) for t, sp, nb in speeds if t <= 320 and t % 8 == 2]
    print(f"  speed t=10..320: {prof}", flush=True)
    late = [(t, sp, nb) for t, sp, nb in speeds if t > 320 and sp > 0.03]
    print(f"  late moving steps (t>320, sp>0.03): count={len(late)}, sample={late[:15]}", flush=True)
