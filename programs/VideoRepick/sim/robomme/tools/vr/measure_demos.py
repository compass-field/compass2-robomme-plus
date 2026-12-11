import sys, json
from pathlib import Path
import h5py, numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from tasks import plus_geo as pg

f = h5py.File("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoRepick.h5", "r")

for ep in sorted(f.keys()):
    g = f[ep]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n = len(ts)
    vid_mask = [bool(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)]
    nv = sum(vid_mask)
    print(f"\n==================== {ep} (nv={nv}, exec={n-nv}, total={n}) ====================")

    # 1. Inspect t=0 front and wrist
    for cam in ("front", "wrist"):
        fr0 = pg.frame_from_h5(g["timestep_0"], cam, 0)
        sc0 = pg.detect(fr0)
        print(f"  t=0 {cam}: n_obj={len(sc0.objects)}, n_drop={len(sc0.dropped)}, plane={[round(x,4) for x in sc0.plane]}, warn={sc0.warnings}")
        for o in sc0.objects:
            print(f"    id={o.id} xy=({o.xy[0]:.3f},{o.xy[1]:.3f}) top={o.top:.3f} area={o.area*1e4:.2f}cm2 lw=({o.length:.3f},{o.width:.3f}) shape={o.shape} kind={o.kind} col={o.colour['name']} rgb={o.colour['rgb']} edge={o.edge}")
        for o in sc0.dropped:
            print(f"    DROP id={o.id} xy=({o.xy[0]:.3f},{o.xy[1]:.3f}) top={o.top:.3f} area={o.area*1e4:.2f}cm2 kind={o.kind} col={o.colour['name']}")

    # 2. Check t=nv (first execution frame)
    for cam in ("front", "wrist"):
        fr_e = pg.frame_from_h5(g[f"timestep_{nv}"], cam, nv)
        sc_e = pg.detect(fr_e)
        print(f"  t={nv} (exec0) {cam}: n_obj={len(sc_e.objects)}, n_drop={len(sc_e.dropped)}")
        for o in sc_e.objects:
            print(f"    id={o.id} xy=({o.xy[0]:.3f},{o.xy[1]:.3f}) top={o.top:.3f} area={o.area*1e4:.2f}cm2 col={o.colour['name']}")

    # 3. Kinematics of expert in video and execution
    eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(n)], dtype=float)
    fingers = np.array([np.mean(g[f"timestep_{t}/obs/gripper_state"][()]) for t in range(n)], dtype=float)
    cmds = np.array([g[f"timestep_{t}/action/joint_action"][()][-1] for t in range(n)], dtype=float)
    # Detect gripper close/open intervals
    closed = fingers < 0.035
    print("  Gripper finger min/max:", round(fingers.min(), 4), round(fingers.max(), 4))
    # Print subgoal boundaries with eef z, finger, cmd
    prev_sg = None
    for t in range(n):
        sg = g[f"timestep_{t}/info/simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode()
        if sg != prev_sg:
            print(f"  boundary t={t:4d} ({'V' if t<nv else 'E'}): sg={sg!r} eef=({eefs[t,0]:.3f},{eefs[t,1]:.3f},{eefs[t,2]:.3f}) finger={fingers[t]:.4f} cmd={cmds[t]:.1f}")
            prev_sg = sg
    # Print min/max z during each execution subgoal
    seg_start = nv
    prev_sg = g[f"timestep_{nv}/info/simple_subgoal"][()]
    if isinstance(prev_sg, bytes): prev_sg = prev_sg.decode()
    for t in range(nv, n + 1):
        sg = None if t == n else g[f"timestep_{t}/info/simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode()
        if sg != prev_sg:
            seg_eef = eefs[seg_start:t]
            seg_fin = fingers[seg_start:t]
            speeds = np.linalg.norm(np.diff(seg_eef[:, :3], axis=0), axis=1) * 20.0 if len(seg_eef) > 1 else np.array([0.0])
            print(f"  EXEC [{seg_start:4d}..{t-1:4d}] ({t-seg_start:3d} steps) {prev_sg!r}: z=[{seg_eef[:,2].min():.3f},{seg_eef[:,2].max():.3f}] fin=[{seg_fin.min():.4f},{seg_fin.max():.4f}] end_eef=({seg_eef[-1,0]:.3f},{seg_eef[-1,1]:.3f},{seg_eef[-1,2]:.3f}) max_spd={speeds.max():.3f}m/s")
            seg_start = t
            prev_sg = sg

    # 4. Track objects every 5 frames during video (t=0..nv-1) to see motion/swaps
    print("  Video motion profile (every 10 frames):")
    prev_xys = None
    for t in range(0, nv, 10):
        fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        sc = pg.detect(fr)
        xys = [o.xy for o in sc.objects]
        disp = 0.0
        if prev_xys and xys:
            # nearest-neighbor max disp
            ds = [min(np.hypot(x[0]-px[0], x[1]-px[1]) for px in prev_xys) for x in xys]
            disp = max(ds)
        prev_xys = xys
        if disp > 0.015 or t in (0, 110, 160, 220, nv - 1 - ((nv-1)%10)):
            print(f"    t={t:3d}: n={len(sc.objects)} max_nn_disp={disp:.3f}m xys={[(round(x[0],3), round(x[1],3)) for x in xys]}")
