#!/usr/bin/env python3
"""Check episode_0 longer_activation, episode_1/2 lift/trail/stick-tip physics, and episode_2 board motion in detail."""
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")
OUT_DIR = Path("<DEV_ROOT>/rs/work/ana/m1")


def backproject(depth_mm, K, ext):
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = (d > 0.02) & (d < 3.0)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts_c = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], axis=-1)
    R, t = ext[:, :3], ext[:, 3]
    return np.einsum("ij,hwj->hwi", R.T, pts_c - t), valid


def make_sheet(frames, labels, cols=6):
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), (20, 20, 20))
    for i, (fr, lbl) in enumerate(zip(frames, labels)):
        im = Image.fromarray(fr)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, min(w, 180), 14], fill=(0, 0, 0))
        dr.text((2, 1), str(lbl), fill=(255, 255, 0))
        canvas.paste(im, ((i % cols) * w, (i // cols) * h))
    return canvas


def main():
    with h5py.File(H5_PATH, "r") as f:
        # 1. Episode 0: e=50..200 step by step (why did e=0..125 take 125 steps?)
        g0 = f["episode_0"]
        tkeys0 = sorted([k for k in g0.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        nv0 = int(sum(bool(g0[tk]["info/is_video_demo"][()]) for tk in tkeys0))
        eef0 = np.array([g0[tk]["obs/eef_state"][()] for tk in tkeys0[nv0:]])
        print("=== EP0 e=50..195 (every 5 steps) ===")
        for k in range(50, 196, 5):
            sg = g0[tkeys0[nv0 + k]]["info/simple_subgoal"][()]
            if isinstance(sg, bytes): sg = sg.decode()
            print(f"  e={k:3d}: p={eef0[k,:3].round(4).tolist()} sg={sg[:35]!r}")

        # 2. Episode 1 & 2: check stick tip in front_depth when hovering at z_draw and z_lift, and white trail visibility
        for ep, check_steps in [("episode_0", [145, 170]), ("episode_1", [140, 210, 230, 280]), ("episode_2", [140, 210, 475, 490, 510, 535, 560, 585])]:
            g = f[ep]
            tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            nv = int(sum(bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys))
            K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
            ext_f = np.asarray(g[tkeys[nv]]["obs/front_camera_extrinsic"][()], dtype=float)
            eef = np.array([g[tk]["obs/eef_state"][()] for tk in tkeys[nv:]])
            print(f"\n=== {ep} stick/trail check ===")
            for k in check_steps:
                rgb = g[tkeys[nv + k]]["obs/front_rgb"][()]
                dep = g[tkeys[nv + k]]["obs/front_depth"][()]
                pts, val = backproject(dep, K_f, ext_f)
                # Count very bright white low-z trail pixels near table (z < 0.025, R,G,B > 210)
                wh = val & (pts[..., 2] < 0.025) & (rgb[..., 0] > 210) & (rgb[..., 1] > 210) & (rgb[..., 2] > 210)
                print(f"  e={k:3d}: p={eef[k,:3].round(4).tolist()} yaw={np.degrees(eef[k,5]):+6.1f}deg white_trail_px={int(wh.sum())}")

        # 3. Episode 2: Detailed board 3 motion (e=450..620) using color segmentation of dark green board 3!
        g2 = f["episode_2"]
        tkeys2 = sorted([k for k in g2.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        nv2 = int(sum(bool(g2[tk]["info/is_video_demo"][()]) for tk in tkeys2))
        K_f = np.asarray(g2["setup/front_camera_intrinsic"][()], dtype=float)
        ext_f = np.asarray(g2[tkeys2[nv2]]["obs/front_camera_extrinsic"][()], dtype=float)
        eef2 = np.array([g2[tk]["obs/eef_state"][()] for tk in tkeys2[nv2:]])
        print("\n=== EP2 Board 3 exact top-face trajectory (e=440..620 every 5 steps) ===")
        b3_frames = []
        b3_labels = []
        for k in range(450, 625, 5):
            rgb = g2[tkeys2[nv2 + k]]["obs/front_rgb"][()]
            dep = g2[tkeys2[nv2 + k]]["obs/front_depth"][()]
            pts, val = backproject(dep, K_f, ext_f)
            # Dark green board: G > R + 20 and G > B + 15, z in [0.115, 0.140], y > 0.08
            r, gr, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
            m = val & (pts[..., 2] > 0.115) & (pts[..., 2] < 0.140) & (pts[..., 1] > 0.08) & (gr > r + 20) & (gr > b + 15)
            xy = np.median(pts[m, :2], axis=0).round(4).tolist() if m.sum() > 5 else None
            print(f"  e={k:3d}: tcp={eef2[k,:3].round(4).tolist()} yaw={np.degrees(eef2[k,5]):+6.1f}  B3_top_xy={xy} (n={int(m.sum())})")
            if k in range(460, 620, 10):
                b3_frames.append(rgb)
                b3_labels.append(f"e{k} y={np.degrees(eef2[k,5]):+.0f}")
        make_sheet(b3_frames, b3_labels, cols=4).save(OUT_DIR / "ep2_board3_motion.png")

        # 4. Also inspect ep1 lift-turn (e=175..275) zoomed sheet!
        g1 = f["episode_1"]
        tkeys1 = sorted([k for k in g1.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        nv1 = int(sum(bool(g1[tk]["info/is_video_demo"][()]) for tk in tkeys1))
        eef1 = np.array([g1[tk]["obs/eef_state"][()] for tk in tkeys1[nv1:]])
        lt_frames, lt_labels = [], []
        for k in range(175, 285, 10):
            lt_frames.append(g1[tkeys1[nv1 + k]]["obs/front_rgb"][()])
            lt_labels.append(f"e{k} z={eef1[k,2]:.3f} y={np.degrees(eef1[k,5]):+.0f}")
        make_sheet(lt_frames, lt_labels, cols=4).save(OUT_DIR / "ep1_lift_turn.png")

if __name__ == "__main__":
    main()
