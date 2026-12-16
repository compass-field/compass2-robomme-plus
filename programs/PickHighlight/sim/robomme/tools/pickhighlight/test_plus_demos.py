#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay Test for PickHighlight (perception, tracker, highlights, VLM, perturbations).

Verifies our full perception, highlight detection, continuous tracking across all rearrangement waves,
and live high-effort VLM highlight verification against the observed expert robot targets on all 3
released Plus H5 demos (easy, medium, hard) — plus synthetic appearance perturbations.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry  # noqa: F401
from tasks import pickhighlight_plus as ph

H5_PATH = Path("<DEV_ROOT>/ph/demos/h5/record_dataset_PickHighlight.h5")
OUT_DIR = Path("<DEV_ROOT>/ph/work/ana/gate_a")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def dec(v):
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v


def load_reset_dict(g):
    t0 = g["timestep_0/obs"]
    return {
        "rgb": np.asarray(t0["front_rgb"][()], dtype=np.uint8),
        "depth": np.asarray(t0["front_depth"][()], dtype=float).squeeze(),
        "extrinsic": np.asarray(t0["front_camera_extrinsic"][()], dtype=float),
        "joints": np.asarray(t0["joint_state"][()], dtype=float),
        "eef": np.asarray(t0["eef_state"][()], dtype=float),
        "finger": float(np.asarray(t0["gripper_state"][()]).ravel()[0]),
        "wrist": np.asarray(t0["wrist_rgb"][()], dtype=np.uint8),
        "wrist_depth": np.asarray(t0["wrist_depth"][()], dtype=float).squeeze(),
        "wrist_extrinsic": np.asarray(t0["wrist_camera_extrinsic"][()], dtype=float),
        "wrist_intrinsics": np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float),
    }


def extract_expert_picks(g, n):
    """Extract observed expert grasp (step, xy) and button press (step, xy) directly from demo trajectories."""
    picks = []
    prev_sg = None
    phases = []
    for t in range(n):
        sg = dec(g[f"timestep_{t}/info/simple_subgoal"][()])
        if sg != prev_sg:
            phases.append((t, sg))
            prev_sg = sg
    btn_xy_obs = None
    for idx, (ts0, sg) in enumerate(phases):
        ts1 = phases[idx + 1][0] if idx + 1 < len(phases) else n
        eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(ts0, ts1)], dtype=float)
        fings = np.array([g[f"timestep_{t}/obs/gripper_state"][()] for t in range(ts0, ts1)], dtype=float).mean(axis=1)
        if "button" in sg and btn_xy_obs is None:
            iz = int(np.argmin(eefs[:, 2]))
            btn_xy_obs = eefs[iz, :2]
        elif "pick up" in sg:
            # Find true grasp moment: finger drops below 0.03 AFTER gripper was open (> 0.032)
            opened = np.where(fings > 0.032)[0]
            start_search = int(opened[0]) if len(opened) else 0
            closed = np.where(fings[start_search:] < 0.028)[0]
            gt = start_search + int(closed[0]) if len(closed) else int(np.argmin(eefs[:, 2]))
            picks.append((ts0 + gt, eefs[gt, :2]))
    return btn_xy_obs, picks


def apply_perturb(rgb: np.ndarray, mode: str) -> np.ndarray:
    f = rgb.astype(np.float32)
    if mode == "dim":
        return np.clip(f * 0.55, 0, 255).astype(np.uint8)
    if mode == "bright":
        return np.clip(f * 1.25 + 25, 0, 255).astype(np.uint8)
    if mode == "warm_tint":
        return np.clip(f * np.array([1.15, 0.95, 0.78]), 0, 255).astype(np.uint8)
    if mode == "blue_tint":
        return np.clip(f * np.array([0.78, 0.95, 1.18]), 0, 255).astype(np.uint8)
    if mode == "white_table":
        # Push table-like warm colors toward bright white (simulates hard bright white table!)
        return np.clip(f * 0.5 + 120, 0, 255).astype(np.uint8)
    return rgb


def replay_episode(f, ep_name: str, run_vlm: bool = True, perturb: str = "clean"):
    g = f[ep_name]
    n = len([k for k in g.keys() if k.startswith("timestep_")])
    meta = json.loads(dec(g["setup/episode_metadata"][()]))
    diff = meta.get("difficulty")
    btn_exp, expert_picks = extract_expert_picks(g, n)

    reset = load_reset_dict(g)
    if perturb != "clean":
        reset["rgb"] = apply_perturb(reset["rgb"], perturb)

    t0_wall = time.time()
    btn_xy, btn_top, plane, init_cubes, init_info = ph.detect_button_and_init(reset)
    btn_err = float(np.linalg.norm(btn_xy - btn_exp))
    tracker = ph.CubeTrackerAndHL(reset, btn_xy, btn_top, plane, init_cubes)

    # Replay every frame of the demo!
    pick_step_set = {st: xy for st, xy in expert_picks}
    pick_matches = []
    max_step_ms = 0.0
    step_times = []
    vlm_rec = None
    hl_final = None
    hl_summary = None

    for t in range(1, n):
        obs = g[f"timestep_{t}/obs"]
        rgb = np.asarray(obs["front_rgb"][()], dtype=np.uint8)
        if perturb != "clean":
            rgb = apply_perturb(rgb, perturb)
        depth = np.asarray(obs["front_depth"][()], dtype=float).squeeze()
        ext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
        q = np.asarray(obs["joint_state"][()], dtype=float)
        eef = np.asarray(obs["eef_state"][()], dtype=float)
        finger = float(np.asarray(obs["gripper_state"][()]).ravel()[0])

        # Simulate held_tid when expert holds a cube above table
        if 0.008 <= finger <= 0.028 and eef[2] > 0.035:
            if tracker.held_tid is None:
                best = min(tracker.tracks.values(), key=lambda tr: float(np.linalg.norm(tr.xy - eef[:2])))
                if float(np.linalg.norm(best.xy - eef[:2])) < 0.04:
                    tracker.held_tid = best.tid
        else:
            tracker.held_tid = None

        ts_a = time.time()
        tracker.update_from_obs(t, rgb, depth, ext, q, eef, finger, watch_hl=(t <= 120))
        dt_ms = (time.time() - ts_a) * 1000.0
        step_times.append(dt_ms)
        if dt_ms > max_step_ms:
            max_step_ms = dt_ms

        # Evaluate highlights right after highlight finishes (t=70)
        if t == 70 and hl_final is None:
            pos_comb, ev, hl_summary = tracker.evaluate_highlights()
            hl_final = list(pos_comb)
            if run_vlm:
                vlm = ph.PickHighlightVLM(OUT_DIR / f"{ep_name}_{perturb}", log=print, max_calls=2, effort="high", timeout=110)
                hl_final, vlm_rec = vlm.verify_highlights(tracker, pos_comb, ev)
            for tid, tr in tracker.tracks.items():
                tr.highlighted = tid in hl_final
            tracker.hl_locked = True

        # At each expert grasp step, check whether the grasped cube matches one of our tracked highlighted cubes!
        if t in pick_step_set:
            gxy = pick_step_set[t]
            best_tid = min(tracker.tracks.keys(), key=lambda tid: float(np.linalg.norm(tracker.tracks[tid].xy - gxy)))
            best_d = float(np.linalg.norm(tracker.tracks[best_tid].xy - gxy))
            is_hl = tracker.tracks[best_tid].highlighted
            pick_matches.append((t, best_tid, is_hl, round(best_d, 4)))

    wall = time.time() - t0_wall
    n_ok = sum(1 for _, _, ok, d in pick_matches if ok and d < 0.035)
    distinct_picked = len(set(tid for _, tid, ok, d in pick_matches if ok and d < 0.035))
    res = {
        "ep": ep_name,
        "diff": diff,
        "perturb": perturb,
        "n_cubes": len(init_cubes),
        "btn_err_mm": round(btn_err * 1000, 1),
        "hl_det": hl_summary["pos_comb"],
        "hl_final": hl_final,
        "hl_margin": hl_summary["margin"],
        "hl_ev_ok": hl_summary["ev_ok"],
        "vlm_ids": vlm_rec["vlm_ids"] if vlm_rec else None,
        "vlm_ok": vlm_rec["ok"] if vlm_rec else None,
        "vlm_s": vlm_rec["latency"] if vlm_rec else None,
        "expert_picks": len(expert_picks),
        "matched_hl_picks": n_ok,
        "distinct_hl_picked": distinct_picked,
        "pick_details": pick_matches,
        "merges": tracker.n_merges,
        "splits": tracker.n_splits_used,
        "med_step_ms": round(float(np.median(step_times)), 1),
        "p90_step_ms": round(float(np.percentile(step_times, 90)), 1),
        "wall_s": round(wall, 1),
    }
    print(
        f"[{ep_name:9s} {diff:6s} {perturb:11s}] cubes={res['n_cubes']:2d} btn_err={res['btn_err_mm']:4.1f}mm "
        f"hl_det={res['hl_det']} vlm={res['vlm_ids']}({res['vlm_s']}s) margin={res['hl_margin']:.3f} | "
        f"TRACKED PICKS: {n_ok}/{len(expert_picks)} (distinct={distinct_picked}) | "
        f"med={res['med_step_ms']}ms p90={res['p90_step_ms']}ms splits={res['splits']}"
    )
    if n_ok != len(expert_picks):
        print(f"   MISMATCH details: {pick_matches}")
    return res


def main():
    results = []
    with h5py.File(H5_PATH, "r") as f:
        print("=== 1. Clean Replay + LIVE High-Effort VLM Verification on All 3 Plus Demos ===")
        for ep in sorted(f.keys()):
            results.append(replay_episode(f, ep, run_vlm=True, perturb="clean"))

        print("\n=== 2. Perturbation Stress on Hard Demo (episode_2) — Detector (VLM off) + White-Table VLM Check ===")
        for mode in ("dim", "bright", "warm_tint", "blue_tint", "white_table"):
            results.append(replay_episode(f, "episode_2", run_vlm=(mode == "white_table"), perturb=mode))

    (OUT_DIR / "gate_a_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved:", OUT_DIR / "gate_a_results.json")


if __name__ == "__main__":
    main()
