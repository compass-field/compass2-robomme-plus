#!/usr/bin/env python3
"""Deep quantitative and visual dissection of released VideoPlaceButton Plus H5 demos."""
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vpb/demos/h5/record_dataset_VideoPlaceButton.h5")
OUT_DIR = Path("<DEV_ROOT>/vpb/work/ana/demos")


def save_sheet(imgs, labels, path, cols=6, scale=1):
    if not imgs:
        return
    h, w = imgs[0].shape[:2]
    tw, th = w * scale, h * scale
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + 18)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (im, lab) in enumerate(zip(imgs, labels)):
        r, c = divmod(i, cols)
        pil = Image.fromarray(im)
        if scale != 1:
            pil = pil.resize((tw, th), Image.NEAREST)
        canvas.paste(pil, (c * tw, r * (th + 18) + 18))
        draw.text((c * tw + 4, r * (th + 18) + 2), lab[:36], fill=(255, 255, 120))
    canvas.save(path)


def analyze_episode(ep_name, g):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup = g["setup"]
    goal = setup["task_goal"][0].decode() if hasattr(setup["task_goal"][0], "decode") else str(setup["task_goal"][0])
    diff = setup["difficulty"][()].decode() if hasattr(setup["difficulty"][()], "decode") else str(setup["difficulty"][()])
    seed = int(setup["seed"][()])
    n = int(g.attrs["frames"])
    n_demo = int(g.attrs["demonstration_frames"])

    print(f"\n================ {ep_name} (diff={diff}, seed={seed}) ================")
    print(f"goal: {goal}")
    print(f"frames={n}, demo_frames={n_demo}, exec_frames={n - n_demo}")

    eefs = np.zeros((n, 6), dtype=float)
    grips = np.zeros((n, 2), dtype=float)
    joints = np.zeros((n, 7), dtype=float)
    is_demo = np.zeros(n, dtype=bool)
    native_steps = np.zeros(n, dtype=int)
    subgoals = []
    grounded = []

    for t in range(n):
        ts = g[f"timestep_{t}"]
        obs = ts["obs"]
        info = ts["info"]
        eefs[t] = obs["eef_state"][()]
        grips[t] = obs["gripper_state"][()]
        joints[t] = obs["joint_state"][()]
        is_demo[t] = bool(info["is_video_demo"][()])
        native_steps[t] = int(info["native_control_step"][()])
        sg = info["simple_subgoal"][()]
        sg = sg.decode() if isinstance(sg, bytes) else str(sg)
        gsg = info["grounded_subgoal"][()]
        gsg = gsg.decode() if isinstance(gsg, bytes) else str(gsg)
        subgoals.append(sg)
        grounded.append(gsg)

    # Group by (is_demo, simple_subgoal)
    print("\n--- Subgoal Timeline (grouped by simple_subgoal) ---")
    prev = None
    seg_start = 0
    segments = []
    for t in range(n):
        key = (bool(is_demo[t]), subgoals[t])
        if key != prev:
            if prev is not None:
                segments.append((seg_start, t - 1, prev[0], prev[1]))
            prev = key
            seg_start = t
    segments.append((seg_start, n - 1, prev[0], prev[1]))

    for s0, s1, dm, sg in segments:
        e1 = eefs[s1, :3]
        g0, g1 = grips[s0, 0], grips[s1, 0]
        ns0, ns1 = native_steps[s0], native_steps[s1]
        zmin, zmax = float(np.min(eefs[s0:s1+1, 2])), float(np.max(eefs[s0:s1+1, 2]))
        tmin = s0 + int(np.argmin(eefs[s0:s1+1, 2]))
        pmin = eefs[tmin, :3]
        phase = "DEMO" if dm else "EXEC"
        print(f"  [{phase}] t={s0:4d}..{s1:4d} (len={s1-s0+1:3d}, native={ns0:4d}..{ns1:4d}) "
              f"grip={g0:.3f}->{g1:.3f} zmin={zmin:.3f}@({pmin[0]:+.3f},{pmin[1]:+.3f}) "
              f"| {sg} | end_gsg={grounded[s1]}")

    # Gripper events
    w = grips[:, 0]
    ev = []
    st, run = "open", 0
    for t in range(n):
        want = "closed" if w[t] < 0.036 else "open"
        run = run + 1 if want != st else 0
        if run >= 3:
            st = want
            t0 = t - 2
            ev.append((t0, "GRASP" if st == "closed" else "RELEASE", bool(is_demo[t0]),
                       [round(float(x), 3) for x in eefs[t0, :3]], round(float(w[t0]), 4)))
            run = 0
    print("\n--- Gripper Events (finger < 0.036) ---")
    for e in ev:
        print(" ", e)

    # Low-z dips during DEMO
    print("\n--- Demo EEF Z dips (z < 0.12) ---")
    z_demo = eefs[:n_demo, 2]
    in_dip, dip_start = False, 0
    for t in range(n_demo):
        if z_demo[t] < 0.12 and not in_dip:
            in_dip, dip_start = True, t
        elif (z_demo[t] >= 0.12 or t == n_demo - 1) and in_dip:
            in_dip = False
            tmin = dip_start + int(np.argmin(z_demo[dip_start:t+1]))
            print(f"  dip t={dip_start:4d}..{t:4d} min@{tmin:4d}: p=({eefs[tmin,0]:+.3f},{eefs[tmin,1]:+.3f},{eefs[tmin,2]:+.3f}) "
                  f"grip={grips[dip_start,0]:.3f}->{grips[tmin,0]:.3f}->{grips[t,0]:.3f} | {subgoals[tmin]}")

    # Check pixel motion across the static tail of DEMO (where swaps happen!)
    print("\n--- Frame-to-frame front RGB motion during DEMO (windows where EEF is static) ---")
    # Compute pixel change every 5 frames during demo
    prev_rgb = g["timestep_0"]["obs"]["front_rgb"][()].astype(float)
    motion_events = []
    for t in range(5, n_demo, 5):
        cur_rgb = g[f"timestep_{t}"]["obs"]["front_rgb"][()].astype(float)
        dp = np.linalg.norm(eefs[t, :3] - eefs[t-5, :3])
        dg = abs(grips[t, 0] - grips[t-5, 0])
        diff = np.mean(np.abs(cur_rgb - prev_rgb), axis=2)
        frac = float((diff > 15).mean())
        if dp < 0.005 and dg < 0.002 and frac > 0.002:
            motion_events.append((t-5, t, round(frac, 4), subgoals[t]))
        prev_rgb = cur_rgb
    # Coalesce contiguous windows
    if motion_events:
        cur_s, cur_e, max_f, sgs = motion_events[0][0], motion_events[0][1], motion_events[0][2], {motion_events[0][3]}
        for s, e, fr, sg in motion_events[1:]:
            if s <= cur_e + 10:
                cur_e = e
                max_f = max(max_f, fr)
                sgs.add(sg)
            else:
                print(f"  static-robot scene motion t={cur_s:4d}..{cur_e:4d} max_frac={max_f:.4f} sgs={sorted(sgs)}")
                cur_s, cur_e, max_f, sgs = s, e, fr, {sg}
        print(f"  static-robot scene motion t={cur_s:4d}..{cur_e:4d} max_frac={max_f:.4f} sgs={sorted(sgs)}")
    else:
        print("  (none detected)")

    # Check plus_geo on demo_0, demo_last, exec_0 (both default h_min=0.006 and h_min=0.002)
    print("\n--- plus_geo.detect on demo_0, demo_last, exec_0 ---")
    for label, idx in [("demo_0", 0), ("demo_last", n_demo - 1), ("exec_0", n_demo)]:
        ts = g[f"timestep_{idx}"]
        fr = pg.frame_from_h5(ts, "front")
        for hm in (0.006, 0.002):
            sc = pg.detect(fr, h_min=hm)
            print(f"  [{label} t={idx} h_min={hm}] n_obj={len(sc.objects)} dropped={len(sc.dropped)} table_z={sc.plane[2]:.4f} warn={sc.warnings}")
            for o in sc.objects:
                print(f"    id={o.id:2d} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} "
                      f"lw=({o.length:.3f},{o.width:.3f}) area={o.area:.5f} shp={o.shape:9s} kind={o.kind:6s} "
                      f"col={o.colour['name']:8s} rgb={tuple(int(x) for x in o.colour['rgb'])} edge={o.edge}")

    # Pixel diff demo_last vs exec_0
    rgb_dlast = g[f"timestep_{n_demo-1}"]["obs"]["front_rgb"][()].astype(float)
    rgb_exec0 = g[f"timestep_{n_demo}"]["obs"]["front_rgb"][()].astype(float)
    diff_img = np.mean(np.abs(rgb_dlast - rgb_exec0), axis=2)
    print(f"\nPixel diff demo_last vs exec_0: mean={diff_img.mean():.2f}, frac>15={(diff_img>15).mean():.4f}")

    # Save contact sheets
    demo_idx = np.linspace(0, n_demo - 1, 24, dtype=int)
    save_sheet([g[f"timestep_{i}"]["obs"]["front_rgb"][()] for i in demo_idx],
               [f"t={i} {subgoals[i][:22]}" for i in demo_idx],
               OUT_DIR / f"{ep_name}_{diff}_demo_overview.png", cols=6)

    # Key segment frames
    seg_imgs, seg_labs = [], []
    for s0, s1, dm, sg in segments:
        mid = (s0 + s1) // 2
        for idx, tag in [(s0, "S"), (mid, "M"), (s1, "E")]:
            seg_imgs.append(g[f"timestep_{idx}"]["obs"]["front_rgb"][()])
            seg_labs.append(("D" if dm else "X") + f"{tag} t={idx} {sg[:18]}")
    save_sheet(seg_imgs, seg_labs, OUT_DIR / f"{ep_name}_{diff}_segments.png", cols=6)

    # Static tail / swap frames (last 200 frames of demo)
    tail_idx = np.linspace(max(0, n_demo - 250), n_demo - 1, 18, dtype=int)
    save_sheet([g[f"timestep_{i}"]["obs"]["front_rgb"][()] for i in tail_idx],
               [f"t={i} {subgoals[i][:22]}" for i in tail_idx],
               OUT_DIR / f"{ep_name}_{diff}_tail.png", cols=6)

    # Exec overview (front + wrist)
    exec_idx = np.linspace(n_demo, n - 1, 12, dtype=int)
    exec_imgs = [np.concatenate([g[f"timestep_{i}"]["obs"]["front_rgb"][()],
                                 g[f"timestep_{i}"]["obs"]["wrist_rgb"][()]], axis=1) for i in exec_idx]
    save_sheet(exec_imgs, [f"x={i-n_demo} z={eefs[i,2]:.2f} g={grips[i,0]:.2f}" for i in exec_idx],
               OUT_DIR / f"{ep_name}_{diff}_exec.png", cols=3)


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_episode(ep, f[ep])


if __name__ == "__main__":
    main()
