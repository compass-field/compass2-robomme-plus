#!/usr/bin/env python3
"""Deep quantitative and visual dissection of released RoboMME-Plus ButtonUnmaskSwap H5 demos."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

H5_PATH = Path("<DEV_ROOT>/bus/demos/h5/record_dataset_ButtonUnmaskSwap.h5")
OUT_DIR = Path("<DEV_ROOT>/bus/work/ana/demo_dissect")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def dec(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        if v.dtype.kind in ("S", "O", "U"):
            return [dec(x) for x in v.flat]
        return v.tolist()
    if hasattr(v, "item"):
        return v.item()
    return v


def read_sub(grp, prefix=""):
    out = {}
    for k in sorted(grp.keys()):
        obj = grp[k]
        if isinstance(obj, h5py.Group):
            out.update(read_sub(obj, f"{prefix}{k}/"))
        else:
            out[f"{prefix}{k}"] = (obj.shape, str(obj.dtype))
    return out


def make_contact_sheet(frames, labels, cols=8, cell_w=256, cell_h=256):
    n = len(frames)
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (img_arr, lbl) in enumerate(zip(frames, labels)):
        r, c = divmod(idx, cols)
        im = Image.fromarray(img_arr).resize((cell_w, cell_h))
        canvas.paste(im, (c * cell_w, r * cell_h))
        draw.rectangle([c * cell_w, r * cell_h, c * cell_w + cell_w, r * cell_h + 18], fill=(0, 0, 0))
        draw.text((c * cell_w + 4, r * cell_h + 3), lbl, fill=(255, 255, 0))
    return canvas


def main():
    with h5py.File(H5_PATH, "r") as f:
        for epk in sorted(f.keys()):
            g = f[epk]
            s = g["setup"]
            diff = dec(s["difficulty"][()])
            seed = dec(s["seed"][()])
            goal = dec(s["task_goal"][()])
            meta = json.loads(dec(s["episode_metadata"][()]))
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            print("=" * 80)
            print(f"{epk} | difficulty={diff} | seed={seed} | T={len(ts)}")
            print(f"  goal: {goal}")
            print(f"  meta: {meta}")
            if epk == "episode_0":
                print("  t0 schema:", read_sub(g[ts[0]]))

            eefs, fingers, is_vids, subgoals = [], [], [], []
            front_ext0 = g[ts[0]]["obs"]["front_camera_extrinsic"][()]
            front_int = s["front_camera_intrinsic"][()]
            print(f"  front_intrinsic:\n{front_int}")
            print(f"  front_extrinsic[0]:\n{front_ext0}")

            # Scan all timesteps for subgoal transitions, gripper events, video_demo flags, eef trajectory
            prev_sg = None
            sg_spans = []
            front_frames = []
            wrist_frames = []
            for t, tk in enumerate(ts):
                step = g[tk]
                obs = step["obs"]
                info = step["info"]
                eef = obs["eef_state"][()].astype(float)
                grip = obs["gripper_state"][()].astype(float)
                eefs.append(eef)
                fingers.append(float(np.mean(grip)))
                is_vid = bool(info["is_video_demo"][()]) if "is_video_demo" in info else False
                is_vids.append(is_vid)
                sg = dec(info["simple_subgoal"][()]) if "simple_subgoal" in info else (
                     dec(info["subgoal"][()]) if "subgoal" in info else "")
                if isinstance(sg, list):
                    sg = sg[0] if sg else ""
                subgoals.append(sg)
                if sg != prev_sg:
                    sg_spans.append((t, sg))
                    prev_sg = sg
                front_frames.append(obs["front_rgb"][()])
                wrist_frames.append(obs["wrist_rgb"][()])

            eefs = np.array(eefs)
            fingers = np.array(fingers)
            print(f"  is_video_demo count: {sum(is_vids)} / {len(ts)}")
            print(f"  subgoal spans ({len(sg_spans)}):")
            for i, (t0, sg) in enumerate(sg_spans):
                t1 = sg_spans[i + 1][0] - 1 if i + 1 < len(sg_spans) else len(ts) - 1
                p0 = np.round(eefs[t0, :3], 3).tolist()
                p1 = np.round(eefs[t1, :3], 3).tolist()
                zmin = float(np.min(eefs[t0:t1+1, 2]))
                zmax = float(np.max(eefs[t0:t1+1, 2]))
                fmin = float(np.min(fingers[t0:t1+1]))
                fmax = float(np.max(fingers[t0:t1+1]))
                print(f"    [{t0:4d}..{t1:4d}] ({t1-t0+1:3d} st) p0={p0} p1={p1} z=[{zmin:.3f},{zmax:.3f}] f=[{fmin:.3f},{fmax:.3f}] | {sg}")

            # Check camera extrinsic constancy
            ext_diff = max(float(np.max(np.abs(g[ts[t]]["obs"]["front_camera_extrinsic"][()] - front_ext0))) for t in range(0, len(ts), 20))
            print(f"  front_camera_extrinsic max drift: {ext_diff:.6f}")

            # Check pixel difference over time to detect motion / unmasking / swaps
            diffs = [0.0] + [float(np.mean(np.abs(front_frames[t].astype(float) - front_frames[t-1].astype(float)))) for t in range(1, len(ts))]
            # Save contact sheet of whole episode (48 frames) and dense early phase (0..250 every 5 steps)
            idxs = np.linspace(0, len(ts) - 1, 48, dtype=int)
            sheet = make_contact_sheet([front_frames[i] for i in idxs], [f"t={i} z={eefs[i,2]:.2f} f={fingers[i]:.3f}" for i in idxs], cols=8, cell_w=200, cell_h=200)
            sheet.save(OUT_DIR / f"{epk}_{diff}_overview.jpg", quality=85)

            early_end = min(len(ts), 260)
            early_idxs = list(range(0, early_end, 5))
            esheet = make_contact_sheet([front_frames[i] for i in early_idxs], [f"t={i}" for i in early_idxs], cols=8, cell_w=200, cell_h=200)
            esheet.save(OUT_DIR / f"{epk}_{diff}_early.jpg", quality=85)

            # Save transition frames (front + wrist side by side)
            t_frames, t_labels = [], []
            for t0, sg in sg_spans:
                for dt in (0, min(15, len(ts)-1-t0)):
                    t = min(len(ts)-1, t0 + dt)
                    combo = np.concatenate([front_frames[t], wrist_frames[t]], axis=1)
                    t_frames.append(combo)
                    t_labels.append(f"t={t} {sg[:28]}")
            tsheet = make_contact_sheet(t_frames, t_labels, cols=4, cell_w=320, cell_h=160)
            tsheet.save(OUT_DIR / f"{epk}_{diff}_transitions.jpg", quality=85)
            print(f"  saved contact sheets in {OUT_DIR}")

if __name__ == "__main__":
    main()
