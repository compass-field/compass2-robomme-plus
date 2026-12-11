import json, sys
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
    print(f"\n================ {ep} (len={n}) ================")
    # 1. Exact frame-by-frame for t=0..30 to see when bins drop
    for t in list(range(0, 26)) + [30, 40, 60, 80, 100, 160, 180, 260]:
        if t >= n: continue
        fr = pg.frame_from_h5(g[ts[t]], "front", step=t)
        sc = pg.detect(fr)
        btns = [o for o in sc.objects if o.area > 0.0040]
        bins = [o for o in sc.objects if 0.0020 < o.area <= 0.0040 and o.top > 0.05]
        cubes = [o for o in sc.objects if o.area <= 0.0020 and o.top <= 0.05]
        other = [o for o in sc.objects if o not in btns and o not in bins and o not in cubes]
        tops = sorted(set(round(o.top, 3) for o in sc.objects))
        tall = [(round(o.top, 3), round(o.area*1e4, 1), [round(float(v), 3) for v in o.xy]) for o in sc.dropped if o.kind == "tall"]
        print(f"  t={t:3d}: btns={len(btns)} bins={len(bins)} cubes={len(cubes)} other={len(other)} tops={tops} tall={tall}")

    # 2. Detailed objects at t=0, t=20, t=260
    for t_chk in [0, 20, 260]:
        fr = pg.frame_from_h5(g[ts[t_chk]], "front", step=t_chk)
        sc = pg.detect(fr)
        print(f"  t={t_chk} objects (areas in cm2):")
        for o in sc.objects:
            cname = o.colour["name"]
            print(f"    id={o.id:2d} kind={o.kind:6s} col={cname:7s} top={o.top:.3f} area_cm2={o.area*1e4:5.1f} LxW=({o.length:.3f},{o.width:.3f}) xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f})")

    # 3. Motion analysis: track bins across t=20..min(n, 400) to measure speed and when motion stops
    prev_bins = None
    max_bin_speed = 0.0
    last_moving_t = 0
    for t in range(15, n, 2):
        fr = pg.frame_from_h5(g[ts[t]], "front", step=t)
        sc = pg.detect(fr)
        bins = [np.asarray(o.xy) for o in sc.objects if 0.0020 < o.area <= 0.0045 and o.top > 0.05]
        if prev_bins is not None and bins and prev_bins:
            dists = [min(np.linalg.norm(b - pb) for pb in prev_bins) for b in bins]
            # ignore large jump > 0.08m (detection flicker)
            valid = [d for d in dists if d < 0.08]
            if valid:
                sp = max(valid) / (2 / 20.0)
                if sp > 0.015:
                    last_moving_t = t
                if sp > max_bin_speed:
                    max_bin_speed = sp
        prev_bins = bins
    print(f"  motion: max_bin_speed={max_bin_speed:.3f} m/s, last_moving_t={last_moving_t}")

    # 4. Expert kinematics per subgoal
    eefs = np.array([g[ts[t]]["obs/eef_state"][()] for t in range(n)])
    grips = np.array([float(np.mean(g[ts[t]]["obs/gripper_state"][()])) for t in range(n)])
    sgs = [g[ts[t]]["info/simple_subgoal"][()].decode() if isinstance(g[ts[t]]["info/simple_subgoal"][()], bytes) else str(g[ts[t]]["info/simple_subgoal"][()]) for t in range(n)]
    seen_labels = []
    for s in sgs:
        if s not in seen_labels:
            seen_labels.append(s)
    for label in seen_labels:
        idx = [i for i, s in enumerate(sgs) if s == label]
        sub_z = eefs[idx, 2]
        sub_g = grips[idx]
        print(f"  subgoal {label!r}: steps={idx[0]}..{idx[-1]} (dur={len(idx)}), z=[{sub_z.min():.3f},{sub_z.max():.3f}], grip=[{sub_g.min():.4f},{sub_g.max():.4f}]")
