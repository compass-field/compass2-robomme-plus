#!/usr/bin/env python3
"""Deep quantitative and visual dissection of the released Plus SwingXtimes H5 demos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from tasks import plus_geo as pg  # noqa: E402


H5_PATH = Path("<DEV_ROOT>/sx/demos/h5/record_dataset_SwingXtimes.h5")
OUT_DIR = Path("<DEV_ROOT>/sx/work/ana/demo_dissection")


def dec(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        if v.size == 1:
            x = v.reshape(-1)[0]
            return x.decode() if isinstance(x, bytes) else str(x)
        return [dec(x) for x in v.tolist()]
    return v


def make_sheet(frames_labeled: list[tuple[str, np.ndarray]], cols: int = 5, tile: int = 256) -> Image.Image:
    n = len(frames_labeled)
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, rows * (tile + 20)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (label, img) in enumerate(frames_labeled):
        r, c = divmod(i, cols)
        im = Image.fromarray(img).resize((tile, tile))
        canvas.paste(im, (c * tile, r * (tile + 20) + 20))
        draw.text((c * tile + 4, r * (tile + 20) + 3), label[:36], fill=(255, 255, 0))
    return canvas


def backproject_frame(depth_mm: np.ndarray, K: np.ndarray, ext: np.ndarray):
    H, W = depth_mm.shape[:2]
    d = depth_mm.reshape(H, W).astype(np.float64) * 1e-3
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = (d > 0.05) & (d < 3.0)
    xc = (u - K[0, 2]) * d / K[0, 0]
    yc = (v - K[1, 2]) * d / K[1, 1]
    zc = d
    R, t = ext[:, :3], ext[:, 3]
    pts_c = np.stack([xc, yc, zc], axis=-1)
    pts_w = np.einsum("ij,hwj->hwi", R.T, pts_c - t[None, None, :])
    return pts_w, valid


def find_target_disks(rgb: np.ndarray, depth_mm: np.ndarray, K: np.ndarray, ext: np.ndarray, table_z: float = 0.0):
    """Detect low flat target disks (and red highlight) on the table from RGB + depth."""
    pts_w, valid = backproject_frame(depth_mm, K, ext)
    x, y, z = pts_w[..., 0], pts_w[..., 1], pts_w[..., 2]
    # Table region where targets live: x in [-0.4, 0.25], y in [-0.45, 0.45], z near table (-0.005..0.015)
    # Note: target thickness in orig is 0.005m (5mm) -> height ~ 0.003..0.012m above table!
    # Also check RGB contrast against table!
    on_table = valid & (x > -0.45) & (x < 0.25) & (y > -0.45) & (y < 0.45) & (z > table_z - 0.01) & (z < table_z + 0.018)
    # Check both height bump (z > table_z + 0.0025) and red highlight
    rf, gf, bf = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    red_hi = on_table & (rf > 120) & (rf > gf * 1.6 + 20) & (rf > bf * 1.6 + 20) & (z < table_z + 0.018)
    # Height-based low flat disks: 0.0025 <= z - table_z <= 0.014
    disk_z = valid & (x > -0.45) & (x < 0.25) & (y > -0.45) & (y < 0.45) & (z > table_z + 0.0025) & (z < table_z + 0.015)
    return pts_w, disk_z, red_hi


def analyze_episode(f: h5py.File, ep_name: str):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    goal = dec(g["setup"]["task_goal"][()])
    K_front = g["setup"]["front_camera_intrinsic"][()].astype(float)
    K_wrist = g["setup"]["wrist_camera_intrinsic"][()].astype(float)
    ext0 = g[ts[0]]["obs"]["front_camera_extrinsic"][()].astype(float)
    print(f"\n================ {ep_name} (N={n}) ================")
    print("Goal:", goal)
    print("K_front:", K_front.tolist())
    print("ext0:", np.round(ext0, 5).tolist())

    # Check if extrinsics change over episode
    ext_diff = 0.0
    for idx in range(0, n, 20):
        e = g[ts[idx]]["obs"]["front_camera_extrinsic"][()].astype(float)
        ext_diff = max(ext_diff, float(np.abs(e - ext0).max()))
    print(f"Max front extrinsic drift over ep: {ext_diff:.6f}")

    # Run plus_geo on t=0 (front and wrist) with default and low h_min
    fr0 = pg.frame_from_h5(g[ts[0]], "front", 0)
    wr0 = pg.frame_from_h5(g[ts[0]], "wrist", 0)
    sc0 = pg.detect(fr0)
    sc0_wb = pg.detect(fr0, white_balance=True)
    sc0_low = pg.detect(fr0, h_min=0.0025)
    print(f"t=0 plus_geo(default): table_z={sc0.plane}, objects={len(sc0.objects)}, dropped={len(sc0.dropped)}")
    for ob in sc0.objects:
        print(f"  obj#{ob.id}: xy=({ob.xy[0]:.3f},{ob.xy[1]:.3f}) top={ob.top:.4f} area={ob.area*1e4:.1f}cm2 LxW=({ob.length:.3f},{ob.width:.3f}) shape={ob.shape} kind={ob.kind} col={ob.colour['name']} rgb={ob.colour['rgb']}")
    print(f"t=0 plus_geo(white_balance=True):")
    for ob in sc0_wb.objects:
        print(f"  obj#{ob.id}: xy=({ob.xy[0]:.3f},{ob.xy[1]:.3f}) col={ob.colour['name']} rgb={ob.colour['rgb']}")
    print(f"t=0 plus_geo(h_min=0.0025): objects={len(sc0_low.objects)}")
    for ob in sc0_low.objects:
        print(f"  obj#{ob.id}: xy=({ob.xy[0]:.3f},{ob.xy[1]:.3f}) top={ob.top:.4f} area={ob.area*1e4:.1f}cm2 LxW=({ob.length:.3f},{ob.width:.3f}) shape={ob.shape} kind={ob.kind} col={ob.colour['name']}")

    # Inspect trajectories: eef, gripper, subgoal, lighting mean RGB
    eefs = np.zeros((n, 6))
    grips = np.zeros((n, 2))
    sgs = []
    rgb_means = np.zeros((n, 3))
    wp_valid = np.zeros(n, dtype=bool)
    wps = np.zeros((n, 7))
    for i, tk in enumerate(ts):
        obs = g[tk]["obs"]
        eefs[i] = obs["eef_state"][()]
        grips[i] = obs["gripper_state"][()]
        rgb = obs["front_rgb"][()]
        rgb_means[i] = rgb.mean(axis=(0, 1))
        sgs.append(dec(g[tk]["info"]["simple_subgoal"][()]))
        wp_valid[i] = bool(g[tk]["action"]["waypoint_action_valid"][()])
        if wp_valid[i]:
            wps[i] = g[tk]["action"]["waypoint_action"][()]

    print(f"Lighting RGB mean range: min={np.round(rgb_means.min(0),1).tolist()} max={np.round(rgb_means.max(0),1).tolist()} std={np.round(rgb_means.std(0),1).tolist()}")

    # Per-subgoal kinematic summary
    bounds = [0]
    for i in range(1, n):
        if sgs[i] != sgs[i - 1]:
            bounds.append(i)
    bounds.append(n)
    print("\nSubgoal segments:")
    for s, e in zip(bounds[:-1], bounds[1:]):
        seg_eef = eefs[s:e]
        seg_g = grips[s:e, 0]
        vel = np.linalg.norm(np.diff(seg_eef[:, :3], axis=0), axis=1) if e - s > 1 else np.array([0.0])
        # Check how long eef dwells near end position
        end_p = seg_eef[-1, :3]
        d_end = np.linalg.norm(seg_eef[:, :3] - end_p, axis=1)
        dwell_1cm = int(np.sum(d_end < 0.01))
        print(f"  [{s:4d}..{e-1:4d}] len={e-s:3d} | {sgs[s]:60s} | z=[{seg_eef[:,2].min():.3f},{seg_eef[:,2].max():.3f}] end=({end_p[0]:+.3f},{end_p[1]:+.3f},{end_p[2]:.3f}) dwell<1cm={dwell_1cm:2d} max_v={vel.max():.4f} g=[{seg_g.min():.4f},{seg_g.max():.4f}]")

    # Track target disks at h_min=0.0025 every 5 steps (or every step around transitions)
    # Identify low flat disks (top < 0.014m, area between 15 and 90 cm^2)
    print("\nTarget disk tracking (every 10 steps + transitions, h_min=0.0025):")
    prev_disks = []
    disk_hist = []
    sample_steps = sorted(set(list(range(0, n, 5)) + [b for b in bounds[:-1]] + [max(0, b - 1) for b in bounds[1:]]))
    for idx in sample_steps:
        fr = pg.frame_from_h5(g[ts[idx]], "front", idx)
        sc = pg.detect(fr, h_min=0.0025)
        disks = [ob for ob in sc.objects if 0.002 <= ob.top <= 0.016 and 0.0015 <= ob.area <= 0.012]
        disks.sort(key=lambda o: o.xy[1])
        disk_hist.append((idx, [(round(float(d.xy[0]), 3), round(float(d.xy[1]), 3), round(float(d.top), 4), round(float(d.area*1e4), 1), d.colour["name"]) for d in disks]))

    # Print whenever any disk moves > 1.5 cm or changes color (red highlight!)
    last_printed = None
    for idx, dl in disk_hist:
        changed = False
        if last_printed is None or len(dl) != len(last_printed):
            changed = True
        else:
            for a, b in zip(dl, last_printed):
                if abs(a[0] - b[0]) > 0.015 or abs(a[1] - b[1]) > 0.015 or a[4] != b[4]:
                    changed = True
        if changed or idx in bounds[:-1]:
            eef_p = np.round(eefs[idx, :3], 3).tolist()
            print(f"  t={idx:4d} eef={eef_p} sg={sgs[idx][:35]:35s} disks={dl}")
            last_printed = dl

    # Save overview contact sheet (25 frames evenly spaced)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, n - 1, 25, dtype=int)
    frames = [(f"t={i} {sgs[i][:24]}", g[ts[i]]["obs"]["front_rgb"][()]) for i in idxs]
    make_sheet(frames, cols=5, tile=256).save(OUT_DIR / f"{ep_name}_overview.png")

    # Save transition contact sheet (front rgb right at each subgoal boundary and -10/+10 around first few)
    t_frames = []
    for b in bounds[:-1]:
        t_frames.append((f"t={b} {sgs[b][:26]}", g[ts[b]]["obs"]["front_rgb"][()]))
    t_frames.append((f"t={n-1} END", g[ts[n-1]]["obs"]["front_rgb"][()]))
    make_sheet(t_frames, cols=5, tile=256).save(OUT_DIR / f"{ep_name}_transitions.png")

    # Save dense frames for first 2 swing visits in ep1/ep2 to watch the dodge!
    if len(bounds) >= 5:
        s0, s2 = bounds[1], min(n - 1, bounds[3] + 10)
        d_idxs = np.linspace(s0, s2, 25, dtype=int)
        d_frames = [(f"t={i} z={eefs[i,2]:.2f} y={eefs[i,1]:+.2f}", g[ts[i]]["obs"]["front_rgb"][()]) for i in d_idxs]
        make_sheet(d_frames, cols=5, tile=256).save(OUT_DIR / f"{ep_name}_dodge_detail.png")

    # Save t=0 front + wrist zoomed
    im0 = Image.new("RGB", (512, 256))
    im0.paste(Image.fromarray(g[ts[0]]["obs"]["front_rgb"][()]), (0, 0))
    im0.paste(Image.fromarray(g[ts[0]]["obs"]["wrist_rgb"][()]), (256, 0))
    im0.save(OUT_DIR / f"{ep_name}_t0_front_wrist.png")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_episode(f, ep)
    print("\nSaved visual sheets to:", OUT_DIR)


if __name__ == "__main__":
    main()
