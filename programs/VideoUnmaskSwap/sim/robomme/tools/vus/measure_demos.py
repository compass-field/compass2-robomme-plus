import sys, json
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmaskSwap.h5")
f = h5py.File(H5_PATH, "r")

for ep_name in sorted(f.keys()):
    e = f[ep_name]
    ts = sorted([int(k.split("_")[1]) for k in e.keys() if k.startswith("timestep_")])
    n = len(ts)
    nv = sum(bool(e[f"timestep_{t}/info/is_video_demo"][()]) for t in ts)
    print(f"=== {ep_name} (n={n}, nv={nv}, exec={n-nv}) ===", flush=True)

    scan_t = sorted(set(list(range(0, min(nv, 60), 2)) + list(range(60, nv, 4)) + [nv-1]))
    cube_frames = []
    cover_frame = None
    for t in scan_t:
        g = e[f"timestep_{t}"]
        sc_f = pg.detect(pg.frame_from_h5(g, "front", step=t))
        sc_w = pg.detect(pg.frame_from_h5(g, "wrist", step=t))
        sc_b = pg.detect_views([pg.frame_from_h5(g, "front", step=t), pg.frame_from_h5(g, "wrist", step=t)])
        tops = [round(o.top, 3) for o in sc_b.objects]
        cols = [o.colour["name"] for o in sc_b.objects]
        if t < 65:
            mx = max(tops) if tops else 0.0
            md = float(np.median(tops)) if tops else 0.0
            print(f"  t={t:3d}: front={len(sc_f.objects)} wrist={len(sc_w.objects)} both={len(sc_b.objects)} max_top={mx:.3f} med_top={md:.3f} cols={cols}", flush=True)
        if cover_frame is None and tops and np.median(tops) > 0.055:
            cover_frame = t
        if t < 45 and tops and np.median(tops) < 0.05:
            cube_frames.append((t, sc_b))

    if cube_frames:
        t_c, sc_c = cube_frames[-1]
        print(f"  LAST UNCOVERED CUBE FRAME t={t_c}: count={len(sc_c.objects)}", flush=True)
        for o in sc_c.objects:
            cname = o.colour["name"]
            crgb = [int(x) for x in o.colour["rgb"]]
            print(f"    cube id={o.id} xy=({o.xy[0]:.3f},{o.xy[1]:.3f}) top={o.top:.3f} area={o.area*1e4:.1f}cm2 col={cname} rgb={crgb}", flush=True)
    print(f"  FIRST COVERED FRAME: t={cover_frame}", flush=True)

    sc_end_b = pg.detect_views([pg.frame_from_h5(e[f"timestep_{nv-1}"], "front", step=nv-1),
                                pg.frame_from_h5(e[f"timestep_{nv-1}"], "wrist", step=nv-1)])
    dropped_str = [(d.kind, round(d.xy[0],3), round(d.xy[1],3), round(d.top,3), round(d.area*1e4,1)) for d in sc_end_b.dropped]
    print(f"  END OF VIDEO t={nv-1}: objects={len(sc_end_b.objects)}, dropped={dropped_str}", flush=True)
    areas = [round(o.area*1e4, 1) for o in sc_end_b.objects]
    tops = [round(o.top, 3) for o in sc_end_b.objects]
    lens = [round(o.length*100, 1) for o in sc_end_b.objects]
    wids = [round(o.width*100, 1) for o in sc_end_b.objects]
    xys = np.array([o.xy for o in sc_end_b.objects])
    min_dist = 999.0
    for i in range(len(xys)):
        for j in range(i+1, len(xys)):
            d = float(np.linalg.norm(xys[i] - xys[j]))
            if d < min_dist:
                min_dist = d
    print(f"  CONTAINER GEOM: areas_cm2={areas} tops_m={tops} lens_cm={lens} wids_cm={wids} min_center_dist={min_dist:.3f}m", flush=True)

    vid_frames_b = []
    for t in range(cover_frame or 40, nv, 8):
        g = e[f"timestep_{t}"]
        sc_b = pg.detect_views([pg.frame_from_h5(g, "front", step=t), pg.frame_from_h5(g, "wrist", step=t)])
        vid_frames_b.append((t, sc_b))
    shifts = []
    counts = [len(sc.objects) for _, sc in vid_frames_b]
    for i in range(1, len(vid_frames_b)):
        t0, s0 = vid_frames_b[i-1]
        t1, s1 = vid_frames_b[i]
        if not s0.objects or not s1.objects:
            continue
        p0 = np.array([o.xy for o in s0.objects])
        p1 = np.array([o.xy for o in s1.objects])
        dmat = np.linalg.norm(p0[:, None, :] - p1[None, :, :], axis=-1)
        nn = dmat.min(axis=0)
        moving = int((nn > 0.004).sum())
        shifts.append((t1, float(nn.max()), moving))
    active = [(t, round(mx, 4), mv) for t, mx, mv in shifts if mx > 0.005]
    print(f"  VIDEO COUNTS (step 2): min={min(counts)} max={max(counts)} median={np.median(counts)}", flush=True)
    print(f"  ACTIVE MOTION WINDOWS (total {len(active)}/{len(shifts)} pairs): first={active[:3]} last={active[-3:]}", flush=True)
    if active:
        mx_disp = max(x[1] for x in active)
        mx_mv = max(x[2] for x in active)
        print(f"    max 2-step disp={mx_disp:.4f}m ({mx_disp/2:.4f}m/step), max moving={mx_mv}", flush=True)

    eefs = np.array([np.array(e[f"timestep_{t}/obs/eef_state"], dtype=float) for t in range(nv, n)])
    grips = np.array([float(np.mean(e[f"timestep_{t}/obs/gripper_state"])) for t in range(nv, n)])
    sgs = []
    for t in range(nv, n):
        v = e[f"timestep_{t}/info/simple_subgoal"][()]
        sgs.append(v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v))
    bnds = [0] + [i for i in range(1, len(sgs)) if sgs[i] != sgs[i-1]] + [len(sgs)]
    print(f"  EXECUTION SUBGOALS:", flush=True)
    for a, b in zip(bnds[:-1], bnds[1:]):
        z_seg = eefs[a:b, 2]
        g_seg = grips[a:b]
        print(f"    [{a:3d}..{b:3d}] ({b-a:3d} steps) {sgs[a]} | z=[{z_seg.min():.3f}, {z_seg.max():.3f}] end_z={z_seg[-1]:.3f} grip=[{g_seg.min():.4f}, {g_seg.max():.4f}] end_g={g_seg[-1]:.4f}", flush=True)
