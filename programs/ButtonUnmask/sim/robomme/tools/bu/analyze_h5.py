#!/usr/bin/env python3
"""Detailed quantitative analysis of all 25 ButtonUnmask demos."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import h5py
import numpy as np

CODE_ROBOMME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROBOMME))

from tasks import plus_geo as geo  # noqa: E402

H5_DEFAULT = Path("$ROBOMME_STD_DIR/tasks/t1_bu/demos/record_dataset_ButtonUnmask.h5")


def make_frame(ep, t, cam="front"):
    return geo.Frame(
        rgb=np.asarray(ep[f"{cam}_rgb"][t]),
        depth=np.asarray(ep[f"{cam}_depth"][t]),
        extrinsic=np.asarray(ep[f"{cam}_extrinsic"][t], dtype=float),
        K=np.asarray(ep[f"{cam}_K"][()], dtype=float),
        q=np.asarray(ep["joints"][t], dtype=float),
        eef=np.asarray(ep["tcp"][t], dtype=float),
        finger=float(ep["fingers"][t, 0]),
        cam=cam,
        step=t,
    )


def parse_goal_colors(goal: str) -> list[str]:
    return re.findall(r"\b(red|green|blue)\s+cube\b", goal.lower())


def analyze(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))

        btn_errs = []
        c1_errs = []
        c2_errs = []
        appear_steps = []
        btn_press_zs = []
        grasp_zs = []
        grasp_fingers = []
        lift_zs = []
        putdown_zs = []
        container_tops = []
        container_areas = []
        button_tops = []
        button_areas = []

        for ek in ep_keys:
            ep = f[ek]
            goal = str(ep.attrs.get("goal", ""))
            diff = str(ep.attrs.get("difficulty", ""))
            colors = parse_goal_colors(goal)
            tcp = np.asarray(ep["tcp"][()], dtype=float)
            fin = np.asarray(ep["fingers"][:, 0], dtype=float)
            act_g = np.asarray(ep["joint_action"][:, 7], dtype=float)
            T = len(tcp)

            # 1. Detect t=0 objects
            sc0 = geo.detect(make_frame(ep, 0, "front"))
            btn = None
            cubes = {}
            for o in sc0.objects:
                if o.colour["name"] in ("grey", "white", "black") or o.area > 0.0025:
                    btn = o
                else:
                    cubes[o.colour["name"]] = o

            if btn is not None:
                button_tops.append(btn.top)
                button_areas.append(btn.area * 1e4)

            # 2. Find when containers appear (check depth/rgb change around cubes or max depth height)
            rgb0 = np.asarray(ep["front_rgb"][0], dtype=float)
            d0 = np.asarray(ep["front_depth"][0], dtype=float)
            appear_t = -1
            for t in range(1, min(60, T)):
                # Check if red/green/blue cube pixels suddenly become grey/higher
                diff_d = np.abs(np.asarray(ep["front_depth"][t], dtype=float) - d0)
                if (diff_d > 25).sum() > 200:
                    # Exclude robot motion at top of image (v < 40)
                    diff_low = np.abs(np.asarray(ep["front_depth"][t], dtype=float)[40:, :] - d0[40:, :])
                    if (diff_low > 25).sum() > 150:
                        appear_t = t
                        break
            appear_steps.append(appear_t)

            # 3. Detect containers at t=appear_t + 5 (before robot gets down)
            sc_c = geo.detect(make_frame(ep, min(appear_t + 5 if appear_t > 0 else 45, T - 1), "front"))
            containers = []
            for o in sc_c.objects:
                if btn is not None and np.linalg.norm(np.array(o.xy) - np.array(btn.xy)) < 0.04:
                    continue
                containers.append(o)
                container_tops.append(o.top)
                container_areas.append(o.area * 1e4)

            # 4. Find button press event (min z in first 130 steps)
            t_btn = int(np.argmin(tcp[:130, 2]))
            btn_xy_exp = tcp[t_btn, :2]
            btn_z_exp = tcp[t_btn, 2]
            btn_press_zs.append(btn_z_exp)
            btn_err = float(np.linalg.norm(btn_xy_exp - np.array(btn.xy))) if btn else 999.0
            btn_errs.append(btn_err)

            # 5. Find grasp events: where finger settles into (0.010, 0.030) while g_cmd < 0
            # (holding a container!)
            holding = (fin > 0.010) & (fin < 0.030) & (act_g < 0)
            # Find contiguous segments of holding
            segs = []
            in_seg = False
            s0 = 0
            for t in range(T):
                if holding[t] and not in_seg:
                    in_seg = True
                    s0 = t
                elif not holding[t] and in_seg:
                    in_seg = False
                    if t - s0 >= 8:
                        segs.append((s0, t - 1))
            if in_seg and T - s0 >= 8:
                segs.append((s0, T - 1))

            # Also check empty closes (fin < 0.005 while g_cmd < 0 after t=130)
            empty_closes = []
            ec = (fin < 0.005) & (act_g < 0) & (np.arange(T) > 130)
            in_ec = False
            e0 = 0
            for t in range(T):
                if ec[t] and not in_ec:
                    in_ec = True
                    e0 = t
                elif not ec[t] and in_ec:
                    in_ec = False
                    if t - e0 >= 5:
                        empty_closes.append((e0, t - 1))
            if in_ec and T - e0 >= 5:
                empty_closes.append((e0, T - 1))

            # Compare grasped positions to target cube positions
            seg_info = []
            for idx_s, (s0, s1) in enumerate(segs):
                g_xy = tcp[s0, :2]
                g_z = tcp[s0, 2]
                g_f = float(np.median(fin[s0:s1 + 1]))
                max_z = float(tcp[s0:s1 + 1, 2].max())
                end_z = float(tcp[s1, 2])
                grasp_zs.append(g_z)
                grasp_fingers.append(g_f)
                lift_zs.append(max_z)
                if idx_s == 0 and len(segs) >= 2:
                    putdown_zs.append(end_z)
                if idx_s < len(colors) and colors[idx_s] in cubes:
                    err = float(np.linalg.norm(g_xy - np.array(cubes[colors[idx_s]].xy)))
                    if idx_s == 0:
                        c1_errs.append(err)
                    else:
                        c2_errs.append(err)
                    # Also distance to nearest container at appear_t+5
                    c_err = min(float(np.linalg.norm(g_xy - np.array(c.xy))) for c in containers) if containers else 999.0
                else:
                    err = 999.0
                    c_err = 999.0
                seg_info.append(f"[{s0}-{s1} z={g_z:.3f}->{max_z:.3f}->{end_z:.3f} f={g_f:.4f} cube_err={err*100:.2f}cm cont_err={c_err*100:.2f}cm]")

            print(
                f"{ek:10s} [{diff:6s}] appear@{appear_t:2d} n_cont={len(containers)} "
                f"cubes={sorted(cubes.keys())} tgt={colors} "
                f"btn_err={btn_err*100:.2f}cm(z={btn_z_exp:.3f}) "
                f"ec={len(empty_closes)} grasps={' '.join(seg_info)}"
            )

        print("\n=== AGGREGATE STATS (25 episodes) ===")
        print(f"Appear step: min={min(appear_steps)} max={max(appear_steps)} vals={sorted(set(appear_steps))}")
        print(f"Button: top={np.min(button_tops):.3f}..{np.max(button_tops):.3f}m, area={np.min(button_areas):.1f}..{np.max(button_areas):.1f}cm2")
        print(f"Button press: z={np.min(btn_press_zs):.3f}..{np.max(btn_press_zs):.3f}m, xy_err mean={np.mean(btn_errs)*100:.2f}cm max={np.max(btn_errs)*100:.2f}cm")
        print(f"Containers: top={np.min(container_tops):.3f}..{np.max(container_tops):.3f}m, area={np.min(container_areas):.1f}..{np.max(container_areas):.1f}cm2")
        print(f"Grasp 1 xy_err vs t=0 cube: n={len(c1_errs)} mean={np.mean(c1_errs)*100:.2f}cm max={np.max(c1_errs)*100:.2f}cm")
        print(f"Grasp 2 xy_err vs t=0 cube: n={len(c2_errs)} mean={np.mean(c2_errs)*100:.2f}cm max={np.max(c2_errs)*100:.2f}cm")
        print(f"Grasp z: min={np.min(grasp_zs):.3f} median={np.median(grasp_zs):.3f} max={np.max(grasp_zs):.3f}")
        print(f"Grasp finger: min={np.min(grasp_fingers):.4f} median={np.median(grasp_fingers):.4f} max={np.max(grasp_fingers):.4f}")
        print(f"Lift max z: min={np.min(lift_zs):.3f} median={np.median(lift_zs):.3f} max={np.max(lift_zs):.3f}")
        print(f"Putdown end z (hard ep1): min={np.min(putdown_zs):.3f} median={np.median(putdown_zs):.3f} max={np.max(putdown_zs):.3f}")


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else H5_DEFAULT
    analyze(p)
