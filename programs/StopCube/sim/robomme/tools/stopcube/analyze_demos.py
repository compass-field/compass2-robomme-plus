#!/usr/bin/env python3
"""Deep quantitative and visual dissection of released StopCube Plus H5 demos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tasks import plus_geo as pg


def make_contact_sheet(frames: list[tuple[str, np.ndarray]], cols: int = 6, tile_w: int = 256) -> Image.Image:
    n = len(frames)
    rows = (n + cols - 1) // cols
    th = tile_w
    sheet = Image.new("RGB", (cols * tile_w, rows * (th + 18)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(frames):
        r, c = divmod(i, cols)
        im = Image.fromarray(img).resize((tile_w, th))
        sheet.paste(im, (c * tile_w, r * (th + 18) + 18))
        draw.text((c * tile_w + 4, r * (th + 18) + 2), label, fill=(255, 255, 100))
    return sheet


def analyze():
    h5_path = Path("<DEV_ROOT>/sc/demos/h5/record_dataset_StopCube.h5")
    out_dir = Path("<DEV_ROOT>/sc/work/ana/demos")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    with h5py.File(h5_path, "r") as f:
        for epk in sorted(f.keys()):
            g = f[epk]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            n = len(ts)
            K = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
            goal = g["setup/task_goal"][()][0]
            if isinstance(goal, bytes):
                goal = goal.decode("utf-8")
            diff = g["setup/difficulty"][()]
            if isinstance(diff, bytes):
                diff = diff.decode("utf-8")
            seed = int(g["setup/seed"][()])

            print(f"\n==================== {epk} ({diff}, seed={seed}, n={n}) ====================", flush=True)
            print(f"Goal: {goal}", flush=True)

            eefs, grippers, joints, subgoals, grounded = [], [], [], [], []
            front_rgbs, wrist_rgbs, front_depths, exts = [], [], [], []

            for tk in ts:
                obs = g[tk]["obs"]
                info = g[tk]["info"]
                eefs.append(np.asarray(obs["eef_state"][()], dtype=float))
                grippers.append(np.asarray(obs["gripper_state"][()], dtype=float))
                joints.append(np.asarray(obs["joint_state"][()], dtype=float))
                front_rgbs.append(np.asarray(obs["front_rgb"][()], dtype=np.uint8))
                wrist_rgbs.append(np.asarray(obs["wrist_rgb"][()], dtype=np.uint8))
                front_depths.append(np.asarray(obs["front_depth"][()], dtype=float).squeeze())
                exts.append(np.asarray(obs["front_camera_extrinsic"][()], dtype=float))
                sg = info["simple_subgoal"][()]
                gsg = info["grounded_subgoal"][()]
                subgoals.append(sg.decode() if isinstance(sg, bytes) else str(sg))
                grounded.append(gsg.decode() if isinstance(gsg, bytes) else str(gsg))

            eefs = np.array(eefs)
            grippers = np.array(grippers)
            joints = np.array(joints)
            ext_diff = max(float(np.abs(e - exts[0]).max()) for e in exts)
            print(f"Front extrinsic max drift: {ext_diff:.6f}")

            geo_frames = [pg.frame_from_h5(g[ts[t]], "front", t) for t in range(n)]
            scenes, tr = pg.detect_video(geo_frames)

            print("\n--- plus_geo detections at sample frames ---")
            for t in (0, 1, 5, 10, 20, n // 4, n // 2, 3 * n // 4, n - 1):
                if t >= n:
                    continue
                sc = scenes[t]
                objs_str = "; ".join(
                    f"#{o.id}(xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} area={o.area*1e4:.1f}cm2 "
                    f"L={o.length:.3f} W={o.width:.3f} col={o.colour['name']} rgb={o.colour['rgb']} kind={o.kind})"
                    for o in sc.objects
                )
                drop_str = "; ".join(
                    f"DROP({o.kind},xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}),top={o.top:.3f},area={o.area*1e4:.1f})"
                    for o in sc.dropped
                )
                print(f"  t={t:3d}: [{objs_str}]" + (f" | {drop_str}" if drop_str else ""))

            print("\n--- GeoTracker summary ---")
            print("  health:", tr.health())
            for tid, track in sorted(tr.tracks.items()):
                pts = np.array([xy for _, xy in track['hist']])
                t_steps = [t for t, _ in track['hist']]
                span_x = float(pts[:, 0].max() - pts[:, 0].min())
                span_y = float(pts[:, 1].max() - pts[:, 1].min())
                speeds = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.maximum(np.diff(t_steps), 1) if len(pts) > 1 else np.array([0.0])
                print(
                    f"  track {tid}: len={len(pts)}/{n} t=[{t_steps[0]}..{t_steps[-1]}] "
                    f"start=({pts[0,0]:+.3f},{pts[0,1]:+.3f}) end=({pts[-1,0]:+.3f},{pts[-1,1]:+.3f}) "
                    f"span=({span_x:.3f},{span_y:.3f}) med_spd={np.median(speeds)*20:.3f}m/s max_spd={speeds.max()*20:.3f}m/s "
                    f"col={track['colour']} top={track['top']:.3f} area={track['area']*1e4:.1f}cm2"
                )

            rgbs_f = np.stack(front_rgbs, axis=0).astype(np.float32)
            bg_median = np.median(rgbs_f, axis=0).astype(np.uint8)
            Image.fromarray(bg_median).save(out_dir / f"{epk}_bg_median.png")
            Image.fromarray(front_rgbs[0]).save(out_dir / f"{epk}_front_t0.png")
            Image.fromarray(wrist_rgbs[0]).save(out_dir / f"{epk}_wrist_t0.png")
            pg.draw_candidates(front_rgbs[0], scenes[0].objects).save(out_dir / f"{epk}_geo_t0.png")

            print("\n--- Robot EEF & Gripper kinematics ---")
            trans = [0] + [t for t in range(1, n) if subgoals[t] != subgoals[t - 1]] + [n - 1]
            for t in sorted(set(trans)):
                print(
                    f"  t={t:3d}: eef_xyz=({eefs[t,0]:+.4f},{eefs[t,1]:+.4f},{eefs[t,2]:+.4f}) "
                    f"rpy=({eefs[t,3]:+.2f},{eefs[t,4]:+.2f},{eefs[t,5]:+.2f}) "
                    f"grip=({grippers[t,0]:.4f},{grippers[t,1]:.4f}) sg={subgoals[t]!r} gsg={grounded[t]!r}"
                )

            press_t = next((t for t in range(n) if "press" in subgoals[t].lower()), max(0, n - 30))
            print(f"\n--- Press phase detail (t={max(0, press_t-5)}..{n-1}) ---")
            for t in range(max(0, press_t - 5), n):
                dz = eefs[t, 2] - eefs[t - 1, 2] if t > 0 else 0.0
                sc = scenes[t]
                mov_s = " ".join(f"#{o.id}({o.xy[0]:+.3f},{o.xy[1]:+.3f},z={o.top:.3f})" for o in sc.objects)
                print(
                    f"  t={t:3d}: z={eefs[t,2]:.4f} (dz={dz:+.4f}) xy=({eefs[t,0]:+.4f},{eefs[t,1]:+.4f}) "
                    f"grip={grippers[t,0]:.4f} | {mov_s}"
                )

            idxs = sorted(set(np.linspace(0, n - 1, min(24, n), dtype=int).tolist()))
            sheet_frames = [(f"t={i} z={eefs[i,2]:.2f}", front_rgbs[i]) for i in idxs]
            make_contact_sheet(sheet_frames, cols=6).save(out_dir / f"{epk}_sheet.png")

            press_idxs = sorted(set(np.linspace(max(0, press_t - 4), n - 1, min(24, n - max(0, press_t - 4)), dtype=int).tolist()))
            ps_frames = [(f"t={i} z={eefs[i,2]:.3f}", front_rgbs[i]) for i in press_idxs]
            make_contact_sheet(ps_frames, cols=6).save(out_dir / f"{epk}_press_sheet.png")

            ws_frames = [(f"w t={i} z={eefs[i,2]:.3f}", wrist_rgbs[i]) for i in press_idxs[:12]]
            make_contact_sheet(ws_frames, cols=6).save(out_dir / f"{epk}_wrist_press_sheet.png")

            traj_data = {
                "difficulty": diff, "seed": seed, "goal": goal, "n": n,
                "press_t": press_t,
                "eef": np.round(eefs, 5).tolist(),
                "gripper": np.round(grippers[:, 0], 5).tolist(),
                "subgoals": subgoals,
                "grounded": grounded,
                "frames": [
                    [{"id": o.id, "xy": [round(float(o.xy[0]), 4), round(float(o.xy[1]), 4)],
                      "top": round(float(o.top), 4), "area_cm2": round(float(o.area * 1e4), 2),
                      "L": round(float(o.length), 4), "W": round(float(o.width), 4),
                      "col": o.colour["name"], "rgb": o.colour["rgb"], "kind": o.kind}
                     for o in sc.objects]
                    for sc in scenes
                ],
            }
            (out_dir / f"{epk}_traj.json").write_text(json.dumps(traj_data))
            summary[epk] = {"difficulty": diff, "seed": seed, "goal": goal, "n": n, "press_t": press_t}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved artifacts to", out_dir, flush=True)


if __name__ == "__main__":
    analyze()
