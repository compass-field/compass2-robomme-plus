#!/usr/bin/env python3
"""Deep quantitative dissection of PatternLock Plus H5 demos."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

H5_PATH = Path("<DEV_ROOT>/pl/demos/h5/record_dataset_PatternLock.h5")
OUT = Path("<DEV_ROOT>/pl/work/ana")
OUT.mkdir(parents=True, exist_ok=True)

def read_str(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return read_str(v.item())
    if isinstance(v, np.ndarray) and v.size == 1:
        return read_str(v.reshape(-1)[0])
    return str(v)

def dump_h5():
    with h5py.File(H5_PATH, "r") as f:
        print("Top keys:", list(f.keys()))
        for ep_name in sorted(f.keys()):
            ep = f[ep_name]
            print(f"\n================ {ep_name} ================")
            if "setup" in ep:
                setup = ep["setup"]
                print("setup attrs:", {k: read_str(v) for k, v in setup.attrs.items()})
                for k in sorted(setup.keys()):
                    val = setup[k][()]
                    if isinstance(val, np.ndarray) and val.size > 20:
                        print(f"  setup/{k}: shape={val.shape} dtype={val.dtype}")
                    else:
                        print(f"  setup/{k}: {val}")
            t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            print(f"Total timesteps: {len(t_keys)}")
            # Inspect structure of timestep_0
            t0 = ep[t_keys[0]]
            def desc(g):
                return {k: (desc(v) if isinstance(v, h5py.Group) else (v.shape, str(v.dtype))) for k, v in g.items()}
            for grp in ("obs", "action", "info"):
                if grp in t0:
                    print(f"  t0/{grp} keys:", desc(t0[grp]))

            # Scan all timesteps
            is_demo = []
            native_step = []
            eefs = []
            joints = []
            grippers = []
            subgoals = []
            eef_acts = []
            j_acts = []
            nj_acts = []
            front_exts = []
            wrist_exts = []
            for tk in t_keys:
                g = ep[tk]
                info = g["info"]
                obs = g["obs"]
                act = g["action"]
                is_demo.append(bool(info["is_video_demo"][()]))
                ns = int(info["native_step"][()]) if "native_step" in info else -1
                native_step.append(ns)
                sg = read_str(info["simple_subgoal"][()]) if "simple_subgoal" in info else (read_str(info["subgoal"][()]) if "subgoal" in info else "")
                subgoals.append(sg)
                eefs.append(np.asarray(obs["eef_state"][()], dtype=float).reshape(-1))
                joints.append(np.asarray(obs["joint_state"][()], dtype=float).reshape(-1))
                grippers.append(np.asarray(obs["gripper_state"][()], dtype=float).reshape(-1))
                if "eef_action" in act:
                    eef_acts.append(np.asarray(act["eef_action"][()], dtype=float).reshape(-1))
                if "joint_action" in act:
                    j_acts.append(np.asarray(act["joint_action"][()], dtype=float).reshape(-1))
                if "native_joint_action" in act:
                    nj_acts.append(np.asarray(act["native_joint_action"][()], dtype=float).reshape(-1))
                if "front_camera_extrinsic" in obs:
                    front_exts.append(np.asarray(obs["front_camera_extrinsic"][()], dtype=float))
                if "wrist_camera_extrinsic" in obs:
                    wrist_exts.append(np.asarray(obs["wrist_camera_extrinsic"][()], dtype=float))

            is_demo = np.array(is_demo)
            eefs = np.array(eefs)
            joints = np.array(joints)
            n_demo = int(is_demo.sum())
            n_exec = int((~is_demo).sum())
            demo_idx = np.where(is_demo)[0]
            exec_idx = np.where(~is_demo)[0]
            print(f"n_demo={n_demo} (idx {demo_idx[0]}..{demo_idx[-1]}), n_exec={n_exec} (idx {exec_idx[0]}..{exec_idx[-1]})")
            print(f"native_step demo: {native_step[demo_idx[0]]}..{native_step[demo_idx[-1]]}, exec: {native_step[exec_idx[0]]}..{native_step[exec_idx[-1]]}")

            # Print subgoal transitions
            print("Subgoal transitions:")
            prev = None
            for i, sg in enumerate(subgoals):
                phase = "DEMO" if is_demo[i] else "EXEC"
                if sg != prev:
                    print(f"  t={i:4d} ({phase}, ns={native_step[i]:4d}): {sg!r} | eef_xyz={np.round(eefs[i,:3],4).tolist()} rpy_deg={np.round(np.rad2deg(eefs[i,3:6]),2).tolist()}")
                    prev = sg
            # Also last frame of demo and exec
            for label, idx in [("DEMO_END", demo_idx[-1]), ("EXEC_START", exec_idx[0]), ("EXEC_END", exec_idx[-1])]:
                print(f"  {label} t={idx}: eef_xyz={np.round(eefs[idx,:3],4).tolist()} rpy_deg={np.round(np.rad2deg(eefs[idx,3:6]),2).tolist()} q={np.round(joints[idx],4).tolist()}")

            # Kinematics summary for DEMO vs EXEC
            for label, idxs in [("DEMO", demo_idx), ("EXEC", exec_idx)]:
                e = eefs[idxs]
                dp = np.linalg.norm(np.diff(e[:, :3], axis=0), axis=1)
                dxy = np.linalg.norm(np.diff(e[:, :2], axis=0), axis=1)
                rpy_deg = np.rad2deg(e[:, 3:6])
                print(f"  {label} stats:")
                print(f"    x range: [{e[:,0].min():.4f}, {e[:,0].max():.4f}], y range: [{e[:,1].min():.4f}, {e[:,1].max():.4f}], z range: [{e[:,2].min():.4f}, {e[:,2].max():.4f}]")
                print(f"    z percentiles (5,25,50,75,95): {np.round(np.percentile(e[:,2], [5,25,50,75,95]), 4).tolist()}")
                print(f"    rpy_deg min: {np.round(rpy_deg.min(0),2).tolist()}, max: {np.round(rpy_deg.max(0),2).tolist()}, median: {np.round(np.median(rpy_deg,0),2).tolist()}")
                print(f"    step speed dp (m/step): med={np.median(dp):.5f}, p90={np.percentile(dp,90):.5f}, max={dp.max():.5f}")
                print(f"    q7 deg range: [{np.rad2deg(joints[idxs,6].min()):.1f}, {np.rad2deg(joints[idxs,6].max()):.1f}]")
            if front_exts:
                fe0 = front_exts[demo_idx[0]]
                fe1 = front_exts[exec_idx[0]]
                print(f"  front_ext demo vs exec max diff: {np.abs(fe0 - fe1).max():.6f}")
                print(f"  front_ext exec:\n{np.round(fe1, 5)}")

            # Render compact contact sheets (demo & exec)
            def make_sheet(idxs, path, n_tiles=16, cols=4):
                sel = np.unique(np.linspace(idxs[0], idxs[-1], min(n_tiles, len(idxs))).round().astype(int))
                tiles = []
                for idx in sel:
                    g = ep[t_keys[idx]]
                    fr = np.asarray(g["obs"]["front_rgb"][()], dtype=np.uint8)
                    wr = np.asarray(g["obs"]["wrist_rgb"][()], dtype=np.uint8)
                    im = Image.fromarray(np.concatenate([fr, wr], axis=1))
                    d = ImageDraw.Draw(im)
                    d.rectangle([0, 0, 170, 16], fill=(0, 0, 0))
                    d.text((2, 2), f"t={idx} z={eefs[idx,2]:.3f}", fill=(255, 255, 0))
                    tiles.append(im)
                tw, th = tiles[0].size
                rows = (len(tiles) + cols - 1) // cols
                canvas = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
                for k, im in enumerate(tiles):
                    canvas.paste(im, ((k % cols) * tw, (k // cols) * th))
                canvas.save(path, quality=85)

            make_sheet(demo_idx, OUT / f"{ep_name}_demo_sheet.jpg", n_tiles=16, cols=4)
            make_sheet(exec_idx, OUT / f"{ep_name}_exec_sheet.jpg", n_tiles=16, cols=4)
            # Save first demo frame and first exec frame full-res PNG for inspection
            Image.fromarray(np.asarray(ep[t_keys[demo_idx[0]]]["obs"]["front_rgb"][()], dtype=np.uint8)).save(OUT / f"{ep_name}_demo0_front.png")
            Image.fromarray(np.asarray(ep[t_keys[exec_idx[0]]]["obs"]["front_rgb"][()], dtype=np.uint8)).save(OUT / f"{ep_name}_exec0_front.png")
            Image.fromarray(np.asarray(ep[t_keys[exec_idx[0]]]["obs"]["wrist_rgb"][()], dtype=np.uint8)).save(OUT / f"{ep_name}_exec0_wrist.png")

if __name__ == "__main__":
    dump_h5()
