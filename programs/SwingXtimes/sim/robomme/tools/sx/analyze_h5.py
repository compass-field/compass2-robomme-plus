#!/usr/bin/env python3
"""Deep dissection of all 25 SwingXtimes training demos: perception, localization bias, trajectory kinematics."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import find_peaks

ROB_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROB_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_sx/demos/record_dataset_SwingXtimes.h5")

NUM_WORDS = {
    "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def parse_goal(goal: str):
    gl = goal.lower()
    m_col = re.search(r"pick up the (\w+) cube", gl)
    color = m_col.group(1) if m_col else None
    m_rep = re.search(r"repeating this back and forth motion (\w+|\d+) times?", gl)
    if m_rep:
        tok = m_rep.group(1)
        n_cycles = int(tok) if tok.isdigit() else NUM_WORDS.get(tok, 1)
    else:
        n_cycles = 1
    # Check order: right-side first vs left-side first
    idx_r = gl.find("right-side target")
    idx_l = gl.find("left-side target")
    first_side = "right" if (idx_r >= 0 and (idx_l < 0 or idx_r < idx_l)) else "left"
    return color, n_cycles, first_side


def classify_scene(scene):
    """Classify objects into cubes, button, and targets from geometry + colour."""
    cubes = []
    buttons = []
    targets = []
    others = []
    for o in scene.objects:
        # Cubes: height ~0.040 (0.028..0.055), area ~15-26 cm2 (0.0010..0.0032 m2), chromatic
        # Button: height ~0.033 (0.022..0.045), area ~40-60 cm2 (0.0032..0.0080 m2)
        # Targets: height ~0.008 (0.005..0.018), area ~35-65 cm2 (0.0030..0.0080 m2)
        if 0.0010 <= o.area <= 0.0032 and 0.025 <= o.top <= 0.055 and not o.colour.get("achromatic", False):
            cubes.append(o)
        elif 0.0030 <= o.area <= 0.0085 and 0.022 <= o.top <= 0.048:
            buttons.append(o)
        elif 0.0030 <= o.area <= 0.0085 and 0.005 <= o.top <= 0.018:
            targets.append(o)
        else:
            others.append(o)
    return cubes, buttons, targets, others


def analyze_all():
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))

        cube_errs, right_errs, left_errs, btn_errs = [], [], [], []
        cube_dxy, right_dxy, left_dxy, btn_dxy = [], [], [], []
        grasp_zs, swing_zs, put_zs, press_zs, grasp_fs = [], [], [], [], []
        ok_count = 0

        for name in ep_names:
            ep = f[name]
            goal = ep.attrs["goal"]
            if isinstance(goal, bytes):
                goal = goal.decode()
            color, n_cycles, first_side = parse_goal(goal)

            joints = np.asarray(ep["joints"])
            fingers = np.asarray(ep["fingers"])
            tcp = np.asarray(ep["tcp"])
            f0 = fingers[:, 0]

            fr0 = plus_geo.Frame(
                rgb=np.asarray(ep["front_rgb"][0]),
                depth=np.asarray(ep["front_depth"][0]),
                extrinsic=np.asarray(ep["front_extrinsic"][0]),
                K=np.asarray(ep["front_K"]),
                q=joints[0, :7],
                eef=tcp[0],
                finger=float(f0[0]),
                cam="front",
                step=0,
            )
            scene0 = plus_geo.detect(fr0)
            cubes, buttons, targets, others = classify_scene(scene0)

            target_cubes = [c for c in cubes if c.colour["name"] == color]
            ok = (len(target_cubes) == 1 and len(buttons) == 1 and len(targets) == 2)
            if ok:
                ok_count += 1
            else:
                print(f"WARN [{name}]: cubes={len(cubes)}({[c.colour['name'] for c in cubes]}) "
                      f"btns={len(buttons)} tgts={len(targets)} others={len(others)}")
                for o in scene0.objects:
                    print(f"   obj {o.id}: col={o.colour['name']} xy={np.round(o.xy,3)} top={o.top:.3f} a={o.area*1e4:.1f}")
                continue

            t_cube = target_cubes[0]
            btn = buttons[0]
            targets.sort(key=lambda o: o.xy[1])
            right_tgt, left_tgt = targets[0], targets[1]

            # Find the LONGEST closed-finger interval (the actual grasp-to-putdown phase)
            closed = f0 < 0.028
            best_s, best_e = -1, -1
            cur_s = -1
            for t in range(len(closed)):
                if closed[t] and cur_s < 0:
                    cur_s = t
                elif not closed[t] and cur_s >= 0:
                    if t - cur_s > best_e - best_s:
                        best_s, best_e = cur_s, t
                    cur_s = -1
            if cur_s >= 0 and len(closed) - cur_s > best_e - best_s:
                best_s, best_e = cur_s, len(closed)

            grasp_p = tcp[best_s, :3]
            put_p = tcp[best_e - 1, :3]
            # Min z near grasp_s
            g_win = tcp[max(0, best_s - 5) : min(len(tcp), best_s + 5), 2]
            grasp_zs.append(float(g_win.min()))
            grasp_fs.append(float(np.median(f0[best_s + 5 : min(best_e, best_s + 30)])))
            put_zs.append(float(put_p[2]))

            # Find closest approach to right_tgt and left_tgt during [best_s, best_e]
            hold_p = tcp[best_s:best_e, :3]
            # Right target visit: min distance to right_tgt.xy
            d_r = np.linalg.norm(hold_p[:, :2] - np.array(right_tgt.xy), axis=1)
            r_idx = int(np.argmin(d_r))
            r_visit = hold_p[r_idx]
            # Left target visit (excluding putdown if n_cycles > 1, or just put_p)
            d_l = np.linalg.norm(hold_p[:, :2] - np.array(left_tgt.xy), axis=1)
            l_idx = int(np.argmin(d_l))
            l_visit = hold_p[l_idx]
            swing_zs.append(float(r_visit[2]))

            # Button press: min z after best_e + 10
            after = tcp[best_e + 10 :, :3]
            pr_idx = int(np.argmin(after[:, 2]))
            press_p = after[pr_idx]
            press_zs.append(float(press_p[2]))

            # Errors: expert - detected
            dc = grasp_p[:2] - np.array(t_cube.xy)
            dr = r_visit[:2] - np.array(right_tgt.xy)
            dl = put_p[:2] - np.array(left_tgt.xy)
            db = press_p[:2] - np.array(btn.xy)

            cube_dxy.append(dc)
            right_dxy.append(dr)
            left_dxy.append(dl)
            btn_dxy.append(db)

            cube_errs.append(float(np.linalg.norm(dc)))
            right_errs.append(float(np.linalg.norm(dr)))
            left_errs.append(float(np.linalg.norm(dl)))
            btn_errs.append(float(np.linalg.norm(db)))

        print(f"\n=== Classification Accuracy: {ok_count}/25 ===")
        for label, dxy, errs in [
            ("Target Cube", np.array(cube_dxy), np.array(cube_errs)),
            ("Right Target", np.array(right_dxy), np.array(right_errs)),
            ("Left Target", np.array(left_dxy), np.array(left_errs)),
            ("Button", np.array(btn_dxy), np.array(btn_errs)),
        ]:
            mean_dxy = dxy.mean(axis=0)
            corr_errs = np.linalg.norm(dxy - mean_dxy, axis=1)
            print(
                f"  {label:12s}: raw mean={errs.mean()*100:.2f}cm max={errs.max()*100:.2f}cm "
                f"| bias dxy=({mean_dxy[0]*100:+.2f}, {mean_dxy[1]*100:+.2f})cm "
                f"| bias-corrected mean={corr_errs.mean()*100:.2f}cm max={corr_errs.max()*100:.2f}cm"
            )

        print("\n=== Kinematics Summary ===")
        print(f"  grasp_z: min={min(grasp_zs):.3f} med={np.median(grasp_zs):.3f} max={max(grasp_zs):.3f}")
        print(f"  grasp_finger: min={min(grasp_fs):.4f} med={np.median(grasp_fs):.4f} max={max(grasp_fs):.4f}")
        print(f"  swing_z: min={min(swing_zs):.3f} med={np.median(swing_zs):.3f} max={max(swing_zs):.3f}")
        print(f"  put_z:   min={min(put_zs):.3f} med={np.median(put_zs):.3f} max={max(put_zs):.3f}")
        print(f"  press_z: min={min(press_zs):.3f} med={np.median(press_zs):.3f} max={max(press_zs):.3f}")


if __name__ == "__main__":
    analyze_all()
