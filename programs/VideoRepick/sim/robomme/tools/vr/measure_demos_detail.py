import sys
import h5py, numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from tasks import plus_geo as pg

f = h5py.File("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoRepick.h5", "r")

for ep in sorted(f.keys()):
    g = f[ep]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n = len(ts)
    nv = sum(bool(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
    print(f"\n=== {ep} (nv={nv}, n={n}) ===")

    # Check exact finger/eef events in video
    eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(n)], dtype=float)
    fingers = np.array([np.mean(g[f"timestep_{t}/obs/gripper_state"][()]) for t in range(n)], dtype=float)
    for t in range(1, nv):
        if (fingers[t-1] >= 0.035 and fingers[t] < 0.035) or (fingers[t-1] < 0.035 and fingers[t] >= 0.035):
            print(f"  vid gripper edge t={t}: finger {fingers[t-1]:.4f}->{fingers[t]:.4f} eef={np.round(eefs[t,:3],3).tolist()}")

    # Check when motion starts/stops at end of video (t=850..nv-1)
    prev = None
    for t in range(880, nv, 5):
        sc = pg.detect(pg.frame_from_h5(g[f"timestep_{t}"], "front", t))
        xys = [o.xy for o in sc.objects]
        d = max(min(np.hypot(x[0]-px[0], x[1]-px[1]) for px in prev) for x in xys) if prev and xys else 0.0
        prev = xys
        print(f"  t={t}: n={len(xys)} max_disp_5f={d:.4f}")

    # Check execution trajectory detail: every 10 steps + gripper transitions
    print("  Execution key steps:")
    for t in range(nv, n):
        sg = g[f"timestep_{t}/info/simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode()
        sg_prev = g[f"timestep_{t-1}/info/simple_subgoal"][()]
        if isinstance(sg_prev, bytes): sg_prev = sg_prev.decode()
        edge = (fingers[t-1] >= 0.035 and fingers[t] < 0.035) or (fingers[t-1] < 0.035 and fingers[t] >= 0.035) or (sg != sg_prev)
        if edge or t in (nv, n-1):
            print(f"    t={t:4d} (e={t-nv:3d}): sg={sg!r} eef={np.round(eefs[t,:3],3).tolist()} fin={fingers[t]:.4f}")

    # Check if non-button objects move during execution (compare t=nv wrist vs t=n-1 wrist or front)
    sc0 = pg.detect(pg.frame_from_h5(g[f"timestep_{nv}"], "front", nv))
    sc1 = pg.detect(pg.frame_from_h5(g[f"timestep_{n-1}"], "front", n-1))
    print(f"  Exec start vs end front objs: start={[(round(o.xy[0],3),round(o.xy[1],3)) for o in sc0.objects]}")
    print(f"  Exec start vs end front objs:   end={[(round(o.xy[0],3),round(o.xy[1],3)) for o in sc1.objects]}")
