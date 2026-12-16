#!/usr/bin/env python3
"""Deep quantitative and visual dissection of VideoRepick Plus H5 demos."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vr/demos/h5/record_dataset_VideoRepick.h5")
OUT_DIR = Path("<DEV_ROOT>/vr/work/ana")


def make_sheet(frames_labeled, cols=6, tile=256):
    if not frames_labeled:
        return None
    rows = (len(frames_labeled) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, rows * tile), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (label, rgb) in enumerate(frames_labeled):
        r, c = divmod(i, cols)
        im = Image.fromarray(rgb).resize((tile, tile))
        canvas.paste(im, (c * tile, r * tile))
        draw.rectangle([c * tile, r * tile, c * tile + tile, r * tile + 18], fill=(0, 0, 0))
        draw.text((c * tile + 4, r * tile + 2), label, fill=(255, 255, 0))
    return canvas


def analyze_episode(f, ep_name):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    setup = g["setup"]
    diff = setup["difficulty"][()].decode() if isinstance(setup["difficulty"][()], bytes) else str(setup["difficulty"][()])
    goal = setup["task_goal"][()][0]
    if isinstance(goal, bytes):
        goal = goal.decode()
    print(f"\n==================== {ep_name} ({diff}) ====================")
    print(f"Goal: {goal}")

    demo_flags, subgoals, fingers, eefs, joints, native_steps = [], [], [], [], [], []
    for k in ts:
        t = g[k]
        info = t["info"]
        obs = t["obs"]
        demo_flags.append(bool(info["is_video_demo"][()]))
        sg = info["simple_subgoal"][()]
        subgoals.append(sg.decode() if isinstance(sg, bytes) else str(sg))
        native_steps.append(int(info["native_control_step"][()]) if "native_control_step" in info else -1)
        fingers.append(float(np.asarray(obs["gripper_state"][()], dtype=float).mean()))
        eefs.append(np.asarray(obs["eef_state"][()], dtype=float).ravel())
        joints.append(np.asarray(obs["joint_state"][()], dtype=float).ravel())

    n_demo = sum(demo_flags)
    print(f"n_total={n}, n_demo={n_demo}, n_exec={n - n_demo}")
    print(f"native_control_step: demo[0]={native_steps[0]}, demo[-1]={native_steps[n_demo-1]}, exec[0]={native_steps[n_demo]}, exec[-1]={native_steps[-1]}")

    # Check camera extrinsics stability
    ext0 = np.asarray(g[ts[0]]["obs"]["front_camera_extrinsic"][()], dtype=float)
    ext_exec0 = np.asarray(g[ts[n_demo]]["obs"]["front_camera_extrinsic"][()], dtype=float)
    ext_end = np.asarray(g[ts[-1]]["obs"]["front_camera_extrinsic"][()], dtype=float)
    print(f"front_extrinsic diff demo0->exec0: {np.max(np.abs(ext0 - ext_exec0)):.6f}, exec0->end: {np.max(np.abs(ext_exec0 - ext_end)):.6f}")
    print(f"front_extrinsic[0]:\n{np.round(ext0, 4)}")

    # Print key events: gripper closes/opens, subgoal boundaries, min/max z per subgoal
    bounds = [0]
    for i in range(1, n):
        if (demo_flags[i], subgoals[i]) != (demo_flags[i-1], subgoals[i-1]):
            bounds.append(i)
    bounds.append(n)
    print("\nSubgoal segments:")
    for a, b in zip(bounds[:-1], bounds[1:]):
        ef = np.array(eefs[a:b])
        fn = np.array(fingers[a:b])
        zmin_i = a + int(np.argmin(ef[:, 2]))
        zmax_i = a + int(np.argmax(ef[:, 2]))
        fmin_i = a + int(np.argmin(fn))
        print(f"  [{a:4d}..{b-1:4d}] (len={b-a:3d}) demo={int(demo_flags[a])} sg={subgoals[a]!r}")
        print(f"     z_min={ef[:,2].min():.3f}@t={zmin_i} xy={np.round(eefs[zmin_i][:2],3).tolist()}, "
              f"z_max={ef[:,2].max():.3f}@t={zmax_i}, f_min={fn.min():.4f}@t={fmin_i} xy={np.round(eefs[fmin_i][:2],3).tolist()} z={eefs[fmin_i][2]:.3f}, "
              f"start_f={fn[0]:.4f} end_f={fn[-1]:.4f}")

    # Run plus_geo on selected frames: t=0, after drop (t~220), mid-static, end-demo, exec0, exec mid, exec end
    sample_ts = sorted(set([0, 50, 100, 150, 215, 225, 250, 300, 400, 500, 600, 700, 800, 900, n_demo - 1, n_demo, min(n-1, n_demo+50), min(n-1, n_demo+150), min(n-1, n_demo+250), min(n-1, n_demo+350), n-1]))
    print("\nplus_geo front detection on sample frames:")
    for t_idx in sample_ts:
        fr = pg.frame_from_h5(g[f"timestep_{t_idx}"], "front", t_idx)
        sc = pg.detect(fr)
        objs_str = ", ".join(
            f"#{o.id}({o.colour.get('name', '?')},xy=({o.xy[0]:.3f},{o.xy[1]:.3f}),top={o.top*1000:.0f}mm,A={o.area*1e4:.1f}cm2,{o.shape},{o.kind})"
            for o in sc.objects
        )
        print(f"  t={t_idx:4d} (demo={int(demo_flags[t_idx])}) n_obj={len(sc.objects)} inliers={sc.plane_inliers:.2f} z0={sc.plane[2]:.4f}: {objs_str}")

    # Check if objects move during execution! Compare rgb diff on table during demo static and during exec
    # Render contact sheets:
    # 1. Demo sheet (30 frames evenly across demo + key transitions)
    demo_idxs = sorted(set(list(np.linspace(0, n_demo - 1, 24, dtype=int)) + [b for b in bounds if b < n_demo]))[:30]
    demo_frames = [(f"t={i} d", g[ts[i]]["obs"]["front_rgb"][()]) for i in demo_idxs]
    make_sheet(demo_frames, cols=6, tile=256).save(OUT_DIR / f"{ep_name}_demo_sheet.png")

    # 2. Exec sheet (24 frames evenly across exec + key transitions)
    exec_idxs = sorted(set(list(np.linspace(n_demo, n - 1, 24, dtype=int)) + [b for b in bounds if n_demo <= b < n]))[:30]
    exec_frames = [(f"t={i} e={i-n_demo}", g[ts[i]]["obs"]["front_rgb"][()]) for i in exec_idxs]
    make_sheet(exec_frames, cols=6, tile=256).save(OUT_DIR / f"{ep_name}_exec_sheet.png")

    # 3. Wrist + front key moments sheet (grasp/drop/button)
    key_ts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        ef = np.array(eefs[a:b])
        zmin_i = a + int(np.argmin(ef[:, 2]))
        key_ts.extend([a, zmin_i, max(a, b - 1)])
    key_ts = sorted(set(key_ts))
    # Limit to 18 pairs
    if len(key_ts) > 18:
        key_ts = [key_ts[i] for i in np.linspace(0, len(key_ts) - 1, 18, dtype=int)]
    pair_frames = []
    for i in key_ts:
        fr_rgb = g[ts[i]]["obs"]["front_rgb"][()]
        wr_rgb = g[ts[i]]["obs"]["wrist_rgb"][()]
        combo = np.concatenate([fr_rgb, wr_rgb], axis=1)
        # resize to 512x256
        pair_frames.append((f"t={i} f={fingers[i]:.3f} z={eefs[i][2]:.2f}", combo))
    # Save pairs sheet (3 cols of 512x256)
    cols = 3
    rows = (len(pair_frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 512, rows * 256), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (label, rgb) in enumerate(pair_frames):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(rgb), (c * 512, r * 256))
        draw.rectangle([c * 512, r * 256, c * 512 + 512, r * 256 + 18], fill=(0, 0, 0))
        draw.text((c * 512 + 4, r * 256 + 2), label, fill=(255, 255, 0))
    canvas.save(OUT_DIR / f"{ep_name}_key_pairs.png")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_episode(f, ep)


if __name__ == "__main__":
    main()
