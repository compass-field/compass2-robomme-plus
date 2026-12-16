#!/usr/bin/env python3
"""Quantitative & visual dissection of the 5 MoveCube Plus H5 demos (strictly public obs/actions)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

H5_PATH = Path("<DEV_ROOT>/mc/demos/h5/record_dataset_MoveCube.h5")
OUT_DIR = Path("<DEV_ROOT>/mc/work/ana/demo_sheets")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_sheet(frames, labels, cols=6, title=""):
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    pad_top = 24 if title else 0
    canvas = Image.new("RGB", (cols * w, rows * h + pad_top), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((6, 4), title, fill=(255, 255, 0))
    for i, (img, lbl) in enumerate(zip(frames, labels)):
        r, c = divmod(i, cols)
        x0, y0 = c * w, r * h + pad_top
        canvas.paste(Image.fromarray(img), (x0, y0))
        draw.rectangle([x0, y0, x0 + w - 1, y0 + 18], fill=(0, 0, 0))
        draw.text((x0 + 3, y0 + 2), lbl, fill=(255, 255, 255))
    return canvas


def decode_str(val):
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return decode_str(val.item())
        return [decode_str(x) for x in val.tolist()]
    return str(val)


def analyze_episode(ep_key: str, g):
    setup = g["setup"]
    variant = decode_str(setup["variant"][()]) if "variant" in setup else "unknown"
    seed = int(setup["seed"][()]) if "seed" in setup else -1
    K_front = np.asarray(setup["front_camera_intrinsic"][()], dtype=float)
    K_wrist = np.asarray(setup["wrist_camera_intrinsic"][()], dtype=float)
    ts_idx = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestep_"))

    demo_ts, exec_ts = [], []
    eefs, joints, fingers, cmd_grips, nat_acts, joint_acts, subgoals, boundaries, nat_steps = (
        [], [], [], [], [], [], [], [], []
    )
    front_ext_demo, front_ext_exec = None, None
    for i in ts_idx:
        t = g[f"timestep_{i}"]
        obs = t["obs"]
        act = t["action"]
        inf = t["info"]
        ivd = bool(inf["is_video_demo"][()])
        if ivd:
            demo_ts.append(i)
            if front_ext_demo is None:
                front_ext_demo = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
        else:
            exec_ts.append(i)
            if front_ext_exec is None:
                front_ext_exec = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
        eefs.append(np.asarray(obs["eef_state"][()], dtype=float))
        joints.append(np.asarray(obs["joint_state"][()], dtype=float))
        gs = np.asarray(obs["gripper_state"][()], dtype=float)
        fingers.append(float(np.mean(gs)))
        ja = np.asarray(act["joint_action"][()], dtype=float)
        joint_acts.append(ja)
        cmd_grips.append(float(ja[-1]))
        na = np.asarray(act["native_joint_action"][()], dtype=float)
        nat_acts.append(na)
        sg = decode_str(inf["simple_subgoal"][()]) if "simple_subgoal" in inf else ""
        subgoals.append(sg)
        boundaries.append(bool(inf["is_subgoal_boundary"][()]) if "is_subgoal_boundary" in inf else False)
        nat_steps.append(int(inf["native_control_step"][()]) if "native_control_step" in inf else i)

    eefs = np.array(eefs)
    joints = np.array(joints)
    fingers = np.array(fingers)
    cmd_grips = np.array(cmd_grips)
    joint_acts = np.array(joint_acts)
    nat_acts = np.array(nat_acts)

    print(f"\n==================== {ep_key} (variant={variant}, seed={seed}) ====================")
    print(f"  demo={len(demo_ts)} frames (0..{demo_ts[-1]}), exec={len(exec_ts)} frames ({exec_ts[0]}..{exec_ts[-1]})")
    print(f"  K_front diag=({K_front[0,0]:.2f}, {K_front[1,1]:.2f}), K_wrist diag=({K_wrist[0,0]:.2f}, {K_wrist[1,1]:.2f})")
    print(f"  front_ext_demo == front_ext_exec: {np.allclose(front_ext_demo, front_ext_exec)}")
    print(f"  front_ext_exec:\n{np.round(front_ext_exec, 4)}")
    print(f"  native_joint_action shape={nat_acts.shape}, joint_action shape={joint_acts.shape}")

    for phase_name, idxs in [("DEMO", demo_ts), ("EXEC", exec_ts)]:
        p = eefs[idxs, :3]
        rpy = eefs[idxs, 3:6]
        f = fingers[idxs]
        cg = cmd_grips[idxs]
        dp = np.linalg.norm(np.diff(p, axis=0), axis=1)
        speed = dp * 20.0  # m/s at 20 Hz
        dq_cmd = np.abs(joint_acts[idxs, :7] - joints[idxs, :7])
        na_vel = nat_acts[idxs, 7:14] if nat_acts.shape[1] >= 14 else np.zeros((len(idxs), 7))
        print(f"  [{phase_name}] n={len(idxs)}, EEF x=[{p[:,0].min():.3f},{p[:,0].max():.3f}] y=[{p[:,1].min():.3f},{p[:,1].max():.3f}] z=[{p[:,2].min():.3f},{p[:,2].max():.3f}]")
        print(f"    EEF speed (m/s): p50={np.median(speed):.3f}, p95={np.percentile(speed,95):.3f}, max={speed.max():.3f} at rel_t={int(np.argmax(speed))}")
        print(f"    |q_cmd - q| max={dq_cmd.max():.3f} rad, nat_dq max={np.abs(na_vel).max():.3f} rad/s")
        print(f"    finger min={f.min():.4f}, max={f.max():.4f}; gripper transitions:")
        # Find gripper transitions
        prev_c = cg[0] > 0
        for rel_i in range(1, len(idxs)):
            cur_c = cg[rel_i] > 0
            if cur_c != prev_c:
                gi = idxs[rel_i]
                lbl_g = "OPEN" if cur_c else "CLOSE"
                print(f"      rel_t={rel_i:4d} (t={gi:4d}): cmd={lbl_g} finger={f[rel_i]:.4f} eef={np.round(p[rel_i],3).tolist()} rpy={np.round(rpy[rel_i],2).tolist()}")
                prev_c = cur_c
        # Find subgoal transitions
        print(f"    subgoals:")
        prev_sg = None
        for rel_i, gi in enumerate(idxs):
            if subgoals[gi] != prev_sg:
                print(f"      rel_t={rel_i:4d} (t={gi:4d}): {subgoals[gi]!r} eef={np.round(p[rel_i],3).tolist()} f={f[rel_i]:.3f}")
                prev_sg = subgoals[gi]

    # Render contact sheets: 18 frames for demo, 18 frames for exec (front+wrist side-by-side? No, separate front and wrist or 256x256 front)
    for phase_name, idxs in [("demo", demo_ts), ("exec", exec_ts)]:
        # Pick 18 evenly spaced frames + gripper transition frames + peak speed frame
        pick = set(np.linspace(0, len(idxs) - 1, 18, dtype=int).tolist())
        # Add peak speed frame
        p = eefs[idxs, :3]
        if len(p) > 1:
            pk = int(np.argmax(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            pick.add(pk)
            pick.add(min(len(idxs) - 1, pk + 3))
        # Add gripper transitions
        cg = cmd_grips[idxs]
        for rel_i in range(1, len(idxs)):
            if (cg[rel_i] > 0) != (cg[rel_i - 1] > 0):
                pick.add(rel_i)
        pick = sorted(pick)[:24]
        front_imgs, wrist_imgs, lbls = [], [], []
        for rel_i in pick:
            gi = idxs[rel_i]
            obs = g[f"timestep_{gi}/obs"]
            front_imgs.append(np.asarray(obs["front_rgb"][()]))
            wrist_imgs.append(np.asarray(obs["wrist_rgb"][()]))
            lbls.append(f"t={rel_i} z={eefs[gi,2]:.2f} f={fingers[gi]:.2f}")
        s_front = make_sheet(front_imgs, lbls, cols=6, title=f"{ep_key} {variant} {phase_name.upper()} FRONT")
        s_front.save(OUT_DIR / f"{ep_key}_{variant}_{phase_name}_front.jpg", quality=88)
        s_wrist = make_sheet(wrist_imgs, lbls, cols=6, title=f"{ep_key} {variant} {phase_name.upper()} WRIST")
        s_wrist.save(OUT_DIR / f"{ep_key}_{variant}_{phase_name}_wrist.jpg", quality=88)


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep_key in sorted(f.keys()):
            analyze_episode(ep_key, f[ep_key])
    print("\nSaved contact sheets to", OUT_DIR)


if __name__ == "__main__":
    main()
