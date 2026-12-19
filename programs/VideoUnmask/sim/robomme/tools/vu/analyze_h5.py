#!/usr/bin/env python3
"""Deep dissection of all 25 VideoUnmask episodes: video dynamics, perception, and execution kinematics."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/pilot/t1_vu/demos/record_dataset_VideoUnmask.h5")
WORK_DIR = Path("$ROBOMME_STD_DIR/pilot/t1_vu/work")


def make_frame(ep, idx, cam="front"):
    return plus_geo.Frame(
        rgb=np.asarray(ep[f"{cam}_rgb"][idx]),
        depth=np.asarray(ep[f"{cam}_depth"][idx]),
        extrinsic=np.asarray(ep[f"{cam}_extrinsic"][idx], dtype=float),
        K=np.asarray(ep[f"{cam}_K"][()], dtype=float),
        q=np.asarray(ep["joints"][idx], dtype=float),
        eef=np.asarray(ep["tcp"][idx], dtype=float),
        finger=float(ep["fingers"][idx][0]),
        cam=cam,
        step=int(idx),
    )


def parse_goal(goal: str) -> list[str]:
    return re.findall(r"hiding the (red|green|blue) cube", goal.lower())


def save_sheet(frames, indices, path: Path, cols=6):
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), "black")
    for n, (f, i) in enumerate(zip(frames, indices)):
        im = Image.fromarray(f)
        ImageDraw.Draw(im).text((4, 2), str(i), fill=(255, 255, 0))
        canvas.paste(im, ((n % cols) * w, (n // cols) * h))
    canvas.save(path)


def main():
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys(), key=lambda s: int(s.split("_")[-1]))

        cube_match_ok = 0
        total_targets = 0
        err_cube_to_container = []
        err_container_to_grasp = []
        err_cube_to_grasp = []
        grasp_zs = []
        lift_zs = []
        putdown_zs = []
        hold_fingers = []
        empty_fingers = []
        min_container_dist = 999.0

        for name in eps:
            ep = f[name]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])
            targets = parse_goal(goal)
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            n_vid = int(is_demo.sum())
            reset_idx = int(np.nonzero(~is_demo)[0][0])

            # Check frame 0 (cubes) vs reset frame (containers)
            sc0 = plus_geo.detect(make_frame(ep, 0))
            scr = plus_geo.detect(make_frame(ep, reset_idx))

            # Check if video frames 0..30 and 35..65 are static
            rgb_vid = np.asarray(ep["front_rgb"][:n_vid])
            # Frame-to-frame max pixel diff
            diffs = np.abs(rgb_vid[1:].astype(int) - rgb_vid[:-1].astype(int)).max(axis=(1, 2, 3))
            change_frames = np.nonzero(diffs > 20)[0] + 1

            # Map cube colors
            cubes_by_col = {}
            for o in sc0.objects:
                c = o.colour["name"]
                if c in ("red", "green", "blue"):
                    cubes_by_col[c] = o

            # Pairwise container distances at reset
            for i in range(len(scr.objects)):
                for j in range(i + 1, len(scr.objects)):
                    d = float(np.linalg.norm(np.array(scr.objects[i].xy) - np.array(scr.objects[j].xy)))
                    if d < min_container_dist:
                        min_container_dist = d

            # Expert grasps (only successful ones with min_f > 0.005)
            tcp = np.asarray(ep["tcp"][reset_idx:], dtype=float)
            fingers = np.asarray(ep["fingers"][reset_idx:], dtype=float)[:, 0]
            g_cmd = np.asarray(ep["joint_action"][reset_idx:], dtype=float)[:, 7]
            closed = g_cmd < 0
            closes = np.nonzero(np.diff(closed.astype(int)) == 1)[0] + 1
            opens = np.nonzero(np.diff(closed.astype(int)) == -1)[0] + 1
            succ_grasps = []
            for c in closes:
                nxt_o = opens[opens > c][0] if np.any(opens > c) else len(tcp) - 1
                min_f = float(np.min(fingers[c:min(c + 20, len(fingers))]))
                if min_f < 0.005:
                    empty_fingers.append(min_f)
                    continue
                hold_fingers.append(min_f)
                max_z_idx = c + int(np.argmax(tcp[c:nxt_o + 1, 2]))
                grasp_zs.append(float(tcp[c, 2]))
                lift_zs.append(float(tcp[max_z_idx, 2]))
                has_open = bool(np.any(opens > c))
                if has_open:
                    putdown_zs.append(float(tcp[nxt_o, 2]))
                succ_grasps.append({
                    "c": int(c),
                    "xy": tcp[c, :2],
                    "z": float(tcp[c, 2]),
                    "lift_z": float(tcp[max_z_idx, 2]),
                    "open_xy": tcp[nxt_o, :2] if has_open else None,
                    "open_z": float(tcp[nxt_o, 2]) if has_open else None,
                })

            # Match each target color -> nearest container at reset -> compare with expert grasp
            ok_ep = True
            if len(succ_grasps) != len(targets):
                print(f"WARN {name}: len(succ_grasps)={len(succ_grasps)} != len(targets)={len(targets)}")
                ok_ep = False
            for ti, col in enumerate(targets):
                total_targets += 1
                if col not in cubes_by_col:
                    print(f"MISS {name}: color {col} not found in frame 0! Found: {list(cubes_by_col.keys())}")
                    ok_ep = False
                    continue
                cube_xy = np.array(cubes_by_col[col].xy)
                # Find nearest container in reset
                best_cont = min(scr.objects, key=lambda o: np.linalg.norm(np.array(o.xy) - cube_xy))
                d_cc = float(np.linalg.norm(np.array(best_cont.xy) - cube_xy))
                err_cube_to_container.append(d_cc)
                if ti < len(succ_grasps):
                    g_xy = succ_grasps[ti]["xy"]
                    d_cg = float(np.linalg.norm(np.array(best_cont.xy) - g_xy))
                    d_ug = float(np.linalg.norm(cube_xy - g_xy))
                    err_container_to_grasp.append(d_cg)
                    err_cube_to_grasp.append(d_ug)
                    if d_cg > 0.02:
                        print(f"LARGE ERR {name} t{ti} ({col}): d_cont_grasp={d_cg*100:.2f}cm d_cube_grasp={d_ug*100:.2f}cm")
                        ok_ep = False
                    else:
                        cube_match_ok += 1
            if not ok_ep or diff == "hard":
                open_info = ""
                if succ_grasps and succ_grasps[0]["open_xy"] is not None:
                    d_put = float(np.linalg.norm(succ_grasps[0]["open_xy"] - succ_grasps[0]["xy"]))
                    open_info = f" | putdown0_dz={succ_grasps[0]['open_z']:.3f} d_xy={d_put*100:.1f}cm"
                print(f"{name:<11} {diff:<6} changes={change_frames.tolist()[:6]} n_cubes={len(sc0.objects)} n_cont={len(scr.objects)} targets={targets}{open_info}")

        print("\n=== SUMMARY ACROSS ALL 25 DEMOS ===")
        print(f"Targets matched (<2cm): {cube_match_ok}/{total_targets}")
        print(f"Min container-to-container distance: {min_container_dist*100:.2f} cm")
        print(f"Cube->Container XY err: mean={np.mean(err_cube_to_container)*100:.2f}cm, max={np.max(err_cube_to_container)*100:.2f}cm")
        print(f"Container->Grasp XY err: mean={np.mean(err_container_to_grasp)*100:.2f}cm, max={np.max(err_container_to_grasp)*100:.2f}cm")
        print(f"Cube->Grasp XY err:      mean={np.mean(err_cube_to_grasp)*100:.2f}cm, max={np.max(err_cube_to_grasp)*100:.2f}cm")
        print(f"Grasp Z:   min={min(grasp_zs):.4f} mean={np.mean(grasp_zs):.4f} max={max(grasp_zs):.4f}")
        print(f"Lift Z:    min={min(lift_zs):.4f} mean={np.mean(lift_zs):.4f} max={max(lift_zs):.4f}")
        if putdown_zs:
            print(f"Putdown Z: min={min(putdown_zs):.4f} mean={np.mean(putdown_zs):.4f} max={max(putdown_zs):.4f}")
        print(f"Hold finger:  min={min(hold_fingers):.4f} mean={np.mean(hold_fingers):.4f} max={max(hold_fingers):.4f}")
        if empty_fingers:
            print(f"Empty finger: min={min(empty_fingers):.4f} max={max(empty_fingers):.4f}")

        # Save execution contact sheet for episode_3 (hard)
        ep = f["episode_3"]
        is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
        r0 = int(np.nonzero(~is_demo)[0][0])
        idx = np.unique(np.linspace(r0, len(is_demo) - 1, 24).round().astype(int))
        save_sheet([np.asarray(ep["front_rgb"][i]) for i in idx], idx - r0, WORK_DIR / "exec_episode_3_hard.png")
        print(f"Saved {WORK_DIR / 'exec_episode_3_hard.png'}")


if __name__ == "__main__":
    main()
