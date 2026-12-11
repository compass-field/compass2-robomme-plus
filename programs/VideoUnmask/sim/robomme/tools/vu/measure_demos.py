import json, sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmask.h5")
OUT_DIR = Path("<DEV_RUNS_DIR>")

f = h5py.File(H5_PATH, "r")

for ep_name in sorted(f.keys()):
    ep = f[ep_name]
    tks = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    nv = sum(bool(ep[tk]["info/is_video_demo"][()]) for tk in tks)
    ne = len(tks) - nv
    print(f"\n==================== {ep_name} (nv={nv}, ne={ne}) ====================")

    # 1. Measure all frames in video with plus_geo (keep tall too so we see structures!)
    prev_summary = None
    cube_events = []  # frames with small/colored objects
    all_vid_objs = []
    for t in range(nv):
        fr = pg.frame_from_h5(ep[f"timestep_{t}"], "front", step=t)
        sc = pg.detect(fr, drop=("fragment",))  # keep tall to inspect static structures
        objs = [(round(o.xy[0], 3), round(o.xy[1], 3), round(o.top, 3), round(o.area * 1e4, 1), o.kind, o.colour['name']) for o in sc.objects]
        all_vid_objs.append((t, sc))
        # Print whenever count changes or every 20 frames
        n_obj = sum(1 for o in sc.objects if o.kind != "tall")
        n_tall = sum(1 for o in sc.objects if o.kind == "tall")
        if t == 0 or t == nv - 1 or (prev_summary is not None and (n_obj, n_tall) != prev_summary):
            print(f"  V t={t:3d}: obj={n_obj} tall={n_tall} | items={[(x,y,top,ar,k[:3],col) for x,y,top,ar,k,col in objs if k != 'tall']}")
            if t == 0 or (prev_summary is not None and n_tall != prev_summary[1]):
                talls = [(x,y,top,ar,col) for x,y,top,ar,k,col in objs if k == "tall"]
                if talls:
                    print(f"    tall structures: {talls}")
        prev_summary = (n_obj, n_tall)

    # 2. Check final video frame vs first execution frame (front + wrist)
    fr_vf = pg.frame_from_h5(ep[f"timestep_{nv-1}"], "front", step=nv-1)
    fr_ef = pg.frame_from_h5(ep[f"timestep_{nv}"], "front", step=nv)
    fr_ew = pg.frame_from_h5(ep[f"timestep_{nv}"], "wrist", step=nv)
    sc_vf = pg.detect(fr_vf)
    sc_ef = pg.detect(fr_ef)
    sc_ew = pg.detect(fr_ew)
    print(f"  End video (t={nv-1}) front: n={len(sc_vf.objects)}, dropped={len(sc_vf.dropped)}")
    for o in sc_vf.objects:
        print(f"    id={o.id} xy=({o.xy[0]:.3f},{o.xy[1]:.3f}) top={o.top:.3f} area={o.area*1e4:.1f}cm2 {o.kind} {o.colour['name']} bbox={o.bbox}")
    print(f"  Start exec (t={nv}) front: n={len(sc_ef.objects)}, wrist: n={len(sc_ew.objects)}")

    # 3. Measure expert execution: grasp/release events, z heights, dwell, retreat
    eefs = np.array([ep[tk]["obs/eef_state"][()] for tk in tks[nv:]], dtype=float)
    gws = np.array([np.mean(ep[tk]["obs/gripper_state"][()]) for tk in tks[nv:]], dtype=float)
    acts = np.array([ep[tk]["action/joint_action"][()] for tk in tks[nv:]], dtype=float)
    subs = [ep[tk]["info/simple_subgoal"][()].decode() if isinstance(ep[tk]["info/simple_subgoal"][()], bytes) else str(ep[tk]["info/simple_subgoal"][()]) for tk in tks[nv:]]
    prev_sub = None
    for i in range(len(eefs)):
        if subs[i] != prev_sub:
            # summarize previous segment
            if prev_sub is not None:
                seg_eef = eefs[seg_start:i]
                seg_gw = gws[seg_start:i]
                print(f"    seg [{seg_start:3d}..{i:3d}] ({i-seg_start:3d} steps) {prev_sub!r}: z=[{seg_eef[:,2].min():.3f},{seg_eef[:,2].max():.3f}] gw=[{seg_gw.min():.4f},{seg_gw.max():.4f}] end_xy=({eefs[i-1,0]:.3f},{eefs[i-1,1]:.3f})")
            seg_start = i
            prev_sub = subs[i]
    seg_eef = eefs[seg_start:]
    seg_gw = gws[seg_start:]
    print(f"    seg [{seg_start:3d}..{len(eefs):3d}] ({len(eefs)-seg_start:3d} steps) {prev_sub!r}: z=[{seg_eef[:,2].min():.3f},{seg_eef[:,2].max():.3f}] gw=[{seg_gw.min():.4f},{seg_gw.max():.4f}] end_xy=({eefs[-1,0]:.3f},{eefs[-1,1]:.3f})")
