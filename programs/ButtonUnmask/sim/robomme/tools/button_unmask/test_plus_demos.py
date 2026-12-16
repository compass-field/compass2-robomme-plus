#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay + Mandatory High-Effort VLM Prompt Validation for ButtonUnmask.

Replays SceneMemory + instruction parsing + evidence self-checks + proactive high-effort VLM
verification over all frames of every released ButtonUnmask Plus H5 demo (easy, medium, hard),
both clean and under synthetic appearance perturbations (dim, warm_tint, blue_tint).
Verifies exact match against expert pickup target coordinates extracted from H5 trajectories.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

CODE_DIR = Path("<DEV_ROOT>/bu/code/sim/robomme")
sys.path.insert(0, str(CODE_DIR))

from runtime import StepObs
from tasks import registry; from tasks import button_unmask_plus as bup

H5_PATH = Path("<DEV_ROOT>/bu/demos/h5/record_dataset_ButtonUnmask.h5")
OUT_DIR = Path("<DEV_ROOT>/bu/work/ana/gate_a")


def perturb_rgb(rgb: np.ndarray, mode: str) -> np.ndarray:
    a = np.asarray(rgb, dtype=float)
    if mode == "clean":
        return rgb
    if mode == "dim":
        return np.clip(a * 0.30, 0, 255).astype(np.uint8)
    if mode == "warm_tint":
        return np.clip(a * np.array([1.25, 0.92, 0.55]), 0, 255).astype(np.uint8)
    if mode == "blue_tint":
        return np.clip(a * np.array([0.55, 0.88, 1.30]), 0, 255).astype(np.uint8)
    if mode == "low_contrast":
        m = a.mean()
        return np.clip(m + 0.38 * (a - m), 0, 255).astype(np.uint8)
    return rgb


def obs_from_h5(g_ts, step: int, front_K, wrist_K, perturb: str = "clean") -> StepObs:
    obs = g_ts["obs"]
    eef = np.asarray(obs["eef_state"][()], dtype=float).ravel()
    q = np.asarray(obs["joint_state"][()], dtype=float).ravel()
    grip = float(np.asarray(obs["gripper_state"][()], dtype=float).ravel()[0])
    rgb = perturb_rgb(np.asarray(obs["front_rgb"][()], dtype=np.uint8), perturb)
    wrist = perturb_rgb(np.asarray(obs["wrist_rgb"][()], dtype=np.uint8), perturb)
    depth = np.asarray(obs["front_depth"][()]).squeeze()
    wdepth = np.asarray(obs["wrist_depth"][()]).squeeze()
    ext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
    wext = np.asarray(obs["wrist_camera_extrinsic"][()], dtype=float)
    return StepObs(
        step=step, p=eef[:3], rpy=eef[3:6], q=q, finger=grip, cmd_gripper=1.0,
        rgb=rgb, wrist=wrist, depth=depth, extrinsic=ext,
        wrist_depth=wdepth, wrist_extrinsic=wext, wrist_K=wrist_K,
    )


def extract_expert_targets(g, ts) -> list[dict]:
    """Extract expert pickup target XYs from the demo trajectory (strictly from public obs/info)."""
    subgoals, eefs, grips = [], [], []
    for tk in ts:
        sg = g[tk]["info"]["simple_subgoal"][()]
        if isinstance(sg, bytes):
            sg = sg.decode()
        subgoals.append(str(sg))
        eefs.append(np.asarray(g[tk]["obs"]["eef_state"][()], dtype=float).ravel())
        grips.append(float(np.asarray(g[tk]["obs"]["gripper_state"][()], dtype=float).ravel()[0]))
    eefs = np.array(eefs)
    grips = np.array(grips)
    targets = []
    start = 0
    n = len(ts)
    for i in range(1, n + 1):
        if i == n or subgoals[i] != subgoals[start]:
            sg = subgoals[start]
            if sg.startswith("pick up"):
                seg = eefs[start:i]
                seg_g = grips[start:i]
                gi = next((j for j in range(len(seg_g)) if 0.012 < seg_g[j] < 0.026 and seg[j, 2] < 0.12), int(np.argmin(seg[:, 2])))
                targets.append({"subgoal": sg, "xy": seg[gi, :2]})
            start = i
    return targets


class DummyCtx:
    def __init__(self, instruction, out_dir, opts, obs0):
        self.instruction = instruction
        self.out = Path(out_dir)
        self.opts = opts
        self.calls = []
        self.max_calls = int(opts.get("max_model_calls", 6))
        self.step_limit = 1200
        self.reset = {"eef": np.concatenate([obs0.p, obs0.rpy]), "intrinsics": None}
        self.trace = lambda d: None

    def log(self, msg):
        print(msg, flush=True)


def check_match(predicted_ids: list[int], settled_bins: list[dict], expert_targets: list[dict], clauses: list[dict]) -> tuple[bool, str]:
    id2xy = {b["id"]: b["xy"] for b in settled_bins}
    if len(predicted_ids) != len(expert_targets):
        return False, f"len mismatch: pred={len(predicted_ids)} ({predicted_ids}) vs expert={len(expert_targets)}"
    # Map each clause to its slice of targets (exact order for 'one', unordered set for 'all')
    pos = 0
    for cl in clauses:
        if cl["mode"] == "all":
            # Count remaining targets in expert matching this color (or rest of list if final clause)
            col = cl["color"]
            k = 0
            while pos + k < len(expert_targets) and col in expert_targets[pos + k]["subgoal"].lower():
                k += 1
            pred_xys = [id2xy[i] for i in predicted_ids[pos:pos + k]]
            exp_xys = [t["xy"] for t in expert_targets[pos:pos + k]]
            used = set()
            for pxy in pred_xys:
                m = next((j for j, exy in enumerate(exp_xys) if j not in used and float(np.linalg.norm(pxy - exy)) < 0.045), None)
                if m is None:
                    return False, f"all-{col} mismatch: pred_ids={predicted_ids[pos:pos+k]}"
                used.add(m)
            pos += k
        else:
            pxy = id2xy[predicted_ids[pos]]
            exy = expert_targets[pos]["xy"]
            d = float(np.linalg.norm(pxy - exy))
            if d > 0.045:
                return False, f"slot {pos} ({cl['color']}) mismatch: d={d*100:.1f}cm pred_id={predicted_ids[pos]}"
            pos += 1
    return True, "exact_match"


def replay_episode(f, ep_name: str, perturb: str = "clean", run_vlm: bool = True):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    diff = g["setup"]["difficulty"][()].decode()
    goal = g["setup"]["task_goal"][()][0].decode()
    front_K = np.asarray(g["setup"]["front_camera_intrinsic"][()], dtype=float)
    wrist_K = np.asarray(g["setup"]["wrist_camera_intrinsic"][()], dtype=float)
    expert_targets = extract_expert_targets(g, ts)

    print(f"\n--- Gate A Replay: {ep_name} ({diff}) | perturb={perturb} | vlm={run_vlm} ---")
    t0 = time.time()
    obs0 = obs_from_h5(g[ts[0]], 0, front_K, wrist_K, perturb=perturb)
    clauses, clean = bup.parse_instruction(goal)
    mem = bup.SceneMemory(log=lambda m: None)
    mem.init_from_reset(obs0, front_K=front_K)

    # Find when demo settles (first pickup step in demo, or step 155)
    t_settle = 155
    for i, tk in enumerate(ts):
        sg = g[tk]["info"]["simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode()
        if sg.startswith("pick up"):
            t_settle = min(len(ts) - 1, i + 10)
            break

    # Replay steps 1..t_settle (every 2 steps + wave transition steps, matching live controller)
    settle_buf = []
    for t in range(1, t_settle + 1):
        if t % 2 == 0 or t >= t_settle - 3 or t in (12, 13, 43, 44, 56, 57, 87, 88, 100, 101, 131, 132):
            o = obs_from_h5(g[ts[t]], t, front_K, wrist_K, perturb=perturb)
            mem.observe(o)
            if t >= t_settle - 3:
                settle_buf.append(o)

    out_dir = OUT_DIR / f"{ep_name}_{diff}_{perturb}_{'vlm' if run_vlm else 'geo'}"
    ctx = DummyCtx(goal, out_dir, {"max_model_calls": 6 if run_vlm else 0, "vlm_effort": "high", "vlm_timeout": 100, "proactive_vlm": run_vlm}, obs0)
    field = bup.ButtonUnmaskField(ctx, mem, clauses, clean)
    field._settle_obs_buf = settle_buf
    field._finalize_binding()

    geo_ids, geo_reasons = mem.solve_plan_geometric(clauses)
    geo_ok, geo_msg = check_match(geo_ids, mem.settled_bins, expert_targets, clauses)
    fin_ok, fin_msg = check_match(field.target_ids, mem.settled_bins, expert_targets, clauses)
    dt = time.time() - t0
    res = {
        "ep": ep_name, "diff": diff, "perturb": perturb, "vlm_enabled": run_vlm,
        "parse_clean": clean, "button_xy": np.round(mem.button_xy, 4).tolist(), "button_top_cm": round(mem.button_top * 100, 2),
        "n_bins": len(mem.settled_bins), "n_waves": len(mem.wave_records),
        "lighting_anom": mem.lighting_anomalous,
        "geo_ids": geo_ids, "geo_ok": geo_ok, "geo_msg": geo_msg,
        "final_ids": field.target_ids, "final_ok": fin_ok, "final_msg": fin_msg,
        "route": field.binding_route, "vlm_calls": len(ctx.calls), "vlm_s": round(field.vlm_spent_s, 1),
        "total_s": round(dt, 1),
    }
    print(f"  RESULT: geo_ok={geo_ok} ({geo_ids}, {geo_msg}) | final_ok={fin_ok} ({field.target_ids}, {fin_msg}) | route={field.binding_route} | vlm_calls={len(ctx.calls)} ({field.vlm_spent_s:.1f}s)")
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    with h5py.File(H5_PATH, "r") as f:
        # 1. Clean replay on all 3 demos with proactive VLM ON
        for ep in sorted(f.keys()):
            results.append(replay_episode(f, ep, perturb="clean", run_vlm=True))
        # 2. Appearance perturbation stress on hard (ep2) & medium (ep1): VLM-OFF vs VLM-ON!
        for ep, pert in [("episode_2", "dim"), ("episode_2", "warm_tint"), ("episode_1", "blue_tint"), ("episode_0", "low_contrast")]:
            results.append(replay_episode(f, ep, perturb=pert, run_vlm=False))
            results.append(replay_episode(f, ep, perturb=pert, run_vlm=True))

    print("\n================ GATE A SUMMARY ================")
    for r in results:
        print(f"  {r['ep']} ({r['diff']:6s}) {r['perturb']:12s} vlm={str(r['vlm_enabled']):5s} -> geo={str(r['geo_ok']):5s} final={str(r['final_ok']):5s} route={r['route']:22s} vlm_s={r['vlm_s']:5.1f}s")
    (OUT_DIR / "summary.json").write_text(json.dumps(results, indent=1))
    clean_pass = all(r["final_ok"] for r in results if r["perturb"] == "clean")
    pert_vlm_on = sum(1 for r in results if r["perturb"] != "clean" and r["vlm_enabled"] and r["final_ok"])
    pert_vlm_off = sum(1 for r in results if r["perturb"] != "clean" and not r["vlm_enabled"] and r["final_ok"])
    pert_tot = sum(1 for r in results if r["perturb"] != "clean" and r["vlm_enabled"])
    print(f"Clean demos: {sum(1 for r in results if r['perturb']=='clean' and r['final_ok'])}/3 | Perturbed demos: VLM-OFF={pert_vlm_off}/{pert_tot} vs VLM-ON={pert_vlm_on}/{pert_tot}")
    if not clean_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
