"""Gate A: Offline Plus-Demo Replay Test for BinFill perception, tracking, held-color check, and perturbations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import plus_geo as pg
from tasks import binfill_perception as bp


def perturb_rgb(rgb: np.ndarray, mode: str) -> np.ndarray:
    x = rgb.astype(np.float32)
    if mode == "clean":
        return rgb
    if mode == "dim35":
        x = x * 0.35
    elif mode == "tint_warm":
        x = x * np.array([1.25, 1.0, 0.65], dtype=np.float32)
    elif mode == "tint_blue":
        x = x * np.array([0.65, 0.90, 1.30], dtype=np.float32)
    elif mode == "bright":
        x = x * 1.35 + 15.0
    return np.clip(x, 0, 255).astype(np.uint8)


def run_demo_replay(h5_path: Path, mode: str = "clean") -> dict:
    report = {}
    with h5py.File(h5_path, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            n = len(ts)
            goal = g["setup/task_goal"][()]
            if isinstance(goal, np.ndarray):
                goal = goal.ravel()[0]
            if isinstance(goal, bytes):
                goal = goal.decode()
            counts, order, ok_parse = bp.parse_binfill_instruction(goal)

            # Reset frame
            fr0 = pg.frame_from_h5(g[ts[0]], "front", 0)
            if mode != "clean":
                fr0 = pg.Frame(rgb=perturb_rgb(fr0.rgb, mode), depth=fr0.depth, extrinsic=fr0.extrinsic,
                               K=fr0.K, q=fr0.q, eef=fr0.eef, finger=fr0.finger, cam="front", step=0)
            layout = bp.fit_scene_layout(fr0)
            tracker = bp.CubeTracker(layout.belt)

            # Extract expert events from H5
            eefs = np.array([np.asarray(g[k]["obs/eef_state"][()], dtype=float) for k in ts])
            grips = np.array([np.asarray(g[k]["obs/gripper_state"][()], dtype=float) for k in ts])
            sgs = [g[k]["info/simple_subgoal"][()].decode() if isinstance(g[k]["info/simple_subgoal"][()], bytes) else str(g[k]["info/simple_subgoal"][()]) for k in ts]
            w = grips[:, 0]
            grasp_steps = [i for i in range(1, n) if w[i] < 0.030 and w[i - 1] >= 0.030][:-1]
            rel_steps = [i for i in range(1, n) if w[i] >= 0.030 and w[i - 1] < 0.030]
            btn_step = n - 1

            # Check fixture accuracy vs expert
            exp_bin_xy = np.median(eefs[rel_steps, :2], axis=0)
            exp_btn_xy = eefs[btn_step, :2]
            bin_err = float(np.linalg.norm(layout.bin_info.xy - exp_bin_xy)) if layout.bin_info else 999.0
            btn_err = float(np.linalg.norm(layout.button_info.xy - exp_btn_xy)) if layout.button_info else 999.0

            # Wrist refinement check at release and right before button press
            w_bin_errs = []
            for ri in rel_steps[:2]:
                t_w = min(n - 1, ri + 6)
                fr_w = pg.frame_from_h5(g[ts[t_w]], "wrist", t_w)
                if mode != "clean":
                    fr_w = pg.Frame(rgb=perturb_rgb(fr_w.rgb, mode), depth=fr_w.depth, extrinsic=fr_w.extrinsic,
                                    K=fr_w.K, q=fr_w.q, eef=fr_w.eef, finger=fr_w.finger, cam="wrist", step=t_w)
                if layout.bin_info:
                    ref = bp.refine_fixture_wrist(fr_w, "bin", layout.bin_info.xy, layout.table_z)
                    if ref is not None:
                        w_bin_errs.append(float(np.linalg.norm(ref - exp_bin_xy)))
            t_wb = max(0, btn_step - 25)
            fr_wb = pg.frame_from_h5(g[ts[t_wb]], "wrist", t_wb)
            if mode != "clean":
                fr_wb = pg.Frame(rgb=perturb_rgb(fr_wb.rgb, mode), depth=fr_wb.depth, extrinsic=fr_wb.extrinsic,
                                 K=fr_wb.K, q=fr_wb.q, eef=fr_wb.eef, finger=fr_wb.finger, cam="wrist", step=t_wb)
            ref_btn = bp.refine_fixture_wrist(fr_wb, "button", layout.button_info.xy, layout.table_z) if layout.button_info else None
            w_btn_err = float(np.linalg.norm(ref_btn - exp_btn_xy)) if ref_btn is not None else -1.0

            # Replay every 5 steps through detect_cubes + tracker, and check grasp target match + held wrist color
            grasp_matches = []
            held_checks = []
            grasp_set = set(grasp_steps)
            for t in range(0, n, 5):
                fr = pg.frame_from_h5(g[ts[t]], "front", t)
                if mode != "clean":
                    fr = pg.Frame(rgb=perturb_rgb(fr.rgb, mode), depth=fr.depth, extrinsic=fr.extrinsic,
                                  K=fr.K, q=fr.q, eef=fr.eef, finger=fr.finger, cam="front", step=t)
                dets = bp.detect_cubes(fr, layout)
                tracker.update(t, dets)

                # Check any grasp occurring in (t+1 .. t+20) against our tracks predicted to that grasp step
                for gi in list(grasp_set):
                    if t <= gi - 15 and t + 5 > gi - 15:
                        # Expected color from subgoal text
                        sg_low = sgs[gi].lower()
                        exp_col = next((c for c in ("red", "green", "blue", "yellow", "orange", "cyan", "purple") if c in sg_low), "?")
                        exp_xy = eefs[gi, :2]
                        best_d, best_col = 999.0, "none"
                        for tr in tracker.tracks.values():
                            p_pred = tr.predict(gi, tracker.global_vel if layout.belt.vel_ready else None)
                            d = float(np.linalg.norm(p_pred - exp_xy))
                            if d < best_d:
                                best_d, best_col = d, tr.best_color
                        grasp_matches.append((gi, exp_col, best_col, round(best_d, 4)))

            # Check held-cube color in wrist_rgb 15 steps after each grasp
            for gi in grasp_steps:
                sg_low = sgs[gi].lower()
                exp_col = next((c for c in ("red", "green", "blue", "yellow", "orange", "cyan", "purple") if c in sg_low), "?")
                t_chk = min(n - 1, gi + 15)
                wrgb = np.asarray(g[ts[t_chk]]["obs/wrist_rgb"][()])
                if mode != "clean":
                    wrgb = perturb_rgb(wrgb, mode)
                c_pred, h_m, sf, _ = bp.classify_held_cube_wrist(wrgb, layout.wb_gain)
                held_checks.append((gi, exp_col, c_pred, round(h_m, 1), round(sf, 2)))

            n_gm_ok = sum(1 for _, ec, bc, d in grasp_matches if ec == bc and d < 0.035)
            n_hc_ok = sum(1 for _, ec, pc, _, _ in held_checks if ec == pc)
            report[ep] = {
                "goal_ok": ok_parse, "counts": counts, "belt": layout.belt.present,
                "vel_m_step": [round(layout.belt.vx, 5), round(layout.belt.vy, 5)],
                "bin_err_mm": round(bin_err * 1000, 1), "btn_err_mm": round(btn_err * 1000, 1),
                "w_bin_err_mm": [round(e * 1000, 1) for e in w_bin_errs],
                "w_btn_err_mm": round(w_btn_err * 1000, 1) if w_btn_err >= 0 else None,
                "wb_gain": layout.wb_gain.round(2).tolist(), "tint": round(layout.tint_strength, 2),
                "grasp_match": f"{n_gm_ok}/{len(grasp_matches)}",
                "held_color": f"{n_hc_ok}/{len(held_checks)}",
                "grasp_details": grasp_matches,
                "held_details": held_checks,
                "warnings": layout.warnings,
            }
    return report


def main():
    h5_path = Path("<DEV_ROOT>/bf/demos/h5/record_dataset_BinFill.h5")
    for mode in ("clean", "dim35", "tint_warm", "tint_blue", "bright"):
        rep = run_demo_replay(h5_path, mode=mode)
        print(f"\n=== Gate A Replay [{mode}] ===")
        for ep, r in rep.items():
            print(f"  {ep}: belt={r['belt']} vel={r['vel_m_step']} bin={r['bin_err_mm']}mm(w:{r['w_bin_err_mm']}) "
                  f"btn={r['btn_err_mm']}mm(w:{r['w_btn_err_mm']}) wb={r['wb_gain']} "
                  f"grasp={r['grasp_match']} held={r['held_color']} warn={r['warnings']}")
            if mode == "clean" or r["grasp_match"].split("/")[0] != r["grasp_match"].split("/")[1] or r["held_color"].split("/")[0] != r["held_color"].split("/")[1]:
                print("    grasps:", r["grasp_details"])
                print("    held:  ", r["held_details"])


if __name__ == "__main__":
    main()
