#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay + Synthetic Perturbation + Offline VLM Validation for VideoUnmask."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from tasks import registry  # noqa: E402,F401
from tasks import videounmask_plus as vu  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vu/demos/h5/record_dataset_VideoUnmask.h5")
SKILL_DIR = CODE_DIR.parents[1] / "skills" / "sim" / "robomme" / "videounmask"


def _load_demo_episode(g):
    n = len([k for k in g.keys() if k.startswith("timestep_")])
    demo_ts = [t for t in range(n) if bool(g[f"timestep_{t}/info/is_video_demo"][()])]
    exec_t0 = demo_ts[-1] + 1
    goal = g["setup/task_goal"][0]
    if isinstance(goal, (bytes, np.bytes_)):
        goal = goal.decode("utf-8")
    fK = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
    wK = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)

    def _pkt(t):
        o = g[f"timestep_{t}/obs"]
        return {
            "rgb": np.asarray(o["front_rgb"][()], dtype=np.uint8),
            "depth": np.asarray(o["front_depth"][()], dtype=np.float64).squeeze(),
            "extrinsic": np.asarray(o["front_camera_extrinsic"][()], dtype=float),
            "intrinsics": fK,
            "wrist": np.asarray(o["wrist_rgb"][()], dtype=np.uint8),
            "wrist_depth": np.asarray(o["wrist_depth"][()], dtype=np.float64).squeeze(),
            "wrist_extrinsic": np.asarray(o["wrist_camera_extrinsic"][()], dtype=float),
            "wrist_intrinsics": wK,
            "joints": np.asarray(o["joint_state"][()], dtype=float)[:7],
            "eef": np.asarray(o["eef_state"][()], dtype=float)[:6],
            "finger": float(np.mean(o["gripper_state"][()])),
        }

    vid = [_pkt(t) for t in demo_ts]
    reset = _pkt(exec_t0)

    # Extract observed expert grasp xy per pick subgoal (from demo actions/eef only — no privileged oracle!)
    expert_picks = []
    prev_cmd = 1.0
    for t in range(exec_t0, n):
        cmd_g = float(g[f"timestep_{t}/action/joint_action"][()][-1])
        if cmd_g < 0 and prev_cmd >= 0:
            eef = np.asarray(g[f"timestep_{t}/obs/eef_state"][()], dtype=float)
            sg = g[f"timestep_{t}/info/simple_subgoal"][()]
            if isinstance(sg, (bytes, np.bytes_)):
                sg = sg.decode("utf-8")
            expert_picks.append({"t": t, "xy": eef[:2].tolist(), "subgoal": sg})
        prev_cmd = cmd_g
    return goal, vid, reset, expert_picks


def _perturb_rgb(rgb: np.ndarray, kind: str) -> np.ndarray:
    a = rgb.astype(np.float64)
    if kind == "dim":
        a = a * 0.35
    elif kind == "bright":
        a = a * 1.65
    elif kind == "tint_warm":
        a = a * np.array([1.35, 0.95, 0.55])
    elif kind == "tint_blue":
        a = a * np.array([0.55, 0.90, 1.40])
    elif kind == "low_contrast":
        a = 128.0 + 0.40 * (a - 128.0)
    return np.clip(a, 0, 255).astype(np.uint8)


def _apply_perturbation(vid: list[dict], reset: dict, kind: str):
    if kind == "clean":
        return vid, reset
    if kind == "short_reveal":
        # Subsample aggressively (every 7 frames) to simulate very brief 4-frame reveals
        return vid[::7] + [vid[-1]], reset
    new_vid = []
    for p in vid:
        q = dict(p)
        q["rgb"] = _perturb_rgb(p["rgb"], kind)
        q["wrist"] = _perturb_rgb(p["wrist"], kind)
        new_vid.append(q)
    new_reset = dict(reset)
    new_reset["rgb"] = _perturb_rgb(reset["rgb"], kind)
    new_reset["wrist"] = _perturb_rgb(reset["wrist"], kind)
    return new_vid, new_reset


def evaluate_groups_against_expert(groups: list[dict], containers: list[vu.ContainerInfo], expert_picks: list[dict]):
    """Check that ordered groups match expert pick sequence (any order within a group) within 3.0cm."""
    by_id = {c.id: c for c in containers}
    flat_pred = []
    for g in groups:
        flat_pred.append((g["color"], list(g["ids"])))
    total_pred = sum(len(ids) for _, ids in flat_pred)
    if total_pred != len(expert_picks):
        return False, f"count_mismatch pred={total_pred} vs expert={len(expert_picks)}"
    idx = 0
    max_err = 0.0
    for col, ids in flat_pred:
        k = len(ids)
        exp_slice = expert_picks[idx:idx + k]
        # Every predicted id in this group must match a distinct expert pick in exp_slice within 3.0cm
        used = set()
        for cid in ids:
            cxy = by_id[cid].xy
            best_j, best_d = None, 99.0
            for j, ep in enumerate(exp_slice):
                if j in used:
                    continue
                d = float(np.linalg.norm(cxy - np.asarray(ep["xy"])))
                if d < best_d:
                    best_d, best_j = d, j
            if best_j is None or best_d > 0.030:
                return False, f"group({col}) id={cid} err={best_d*100:.1f}cm > 3.0cm"
            used.add(best_j)
            max_err = max(max_err, best_d)
        idx += k
    return True, f"exact_match(max_err={max_err*1000:.1f}mm)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Also validate real VLM compile calls via broker")
    ap.add_argument("--out", type=Path, default=Path("<DEV_ROOT>/vu/work/ana/gate_a"))
    ap.add_argument("--perturbations", default="clean,dim,tint_warm,tint_blue,low_contrast,short_reveal")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    perts = [p.strip() for p in args.perturbations.split(",") if p.strip()]

    results = []
    with h5py.File(H5_PATH, "r") as f:
        for ep_key in sorted(f.keys()):
            goal, vid0, reset0, expert_picks = _load_demo_episode(f[ep_key])
            for pert in perts:
                vid, reset = _apply_perturbation(vid0, reset0, pert)
                logs = []
                containers, tall, table_z = vu.detect_exec0_layout(reset, log=logs.append)
                meta = vu.analyze_conditioning_video(vid, reset, containers, table_z, log=logs.append)
                parsed, flags = vu.parse_instruction(goal)
                geo_groups, geo_issues = vu.bind_targets_from_geometry(containers, parsed)
                geo_ok, geo_msg = evaluate_groups_against_expert(geo_groups, containers, expert_picks)

                row = {
                    "ep": ep_key,
                    "pert": pert,
                    "n_containers": len(containers),
                    "n_tall": len(tall),
                    "geo_ok": geo_ok,
                    "geo_msg": geo_msg,
                    "geo_issues": geo_issues,
                    "lighting_anom": meta.get("lighting", {}).get("lighting_anomaly", False),
                    "vlm_ok": None,
                    "vlm_msg": None,
                    "vlm_wall_s": None,
                }

                # Run real VLM validation on clean all 3 demos + any perturbed case where geo failed or ep2/hard tint
                run_vlm_here = args.vlm and (pert == "clean" or not geo_ok or (ep_key == "episode_2" and pert in ("tint_warm", "dim")))
                if run_vlm_here:
                    ep_out = args.out / f"{ep_key}_{pert}"
                    ctx = SimpleNamespace(
                        instruction=goal,
                        reset=reset,
                        out=ep_out,
                        skill=SKILL_DIR,
                        opts={"vlm_effort": "high", "vlm_timeout": 110},
                        calls=[],
                        max_calls=4,
                        log=logs.append,
                    )
                    vlm_ans = vu.call_vlm_compile(ctx, vid, containers, meta, table_z, geo_groups, [f"gate_a:{pert}"])
                    vlm_groups = vu.validate_vlm_groups(vlm_ans, containers)
                    if vlm_groups is not None:
                        vok, vmsg = evaluate_groups_against_expert(vlm_groups, containers, expert_picks)
                        row["vlm_ok"] = vok
                        row["vlm_msg"] = vmsg
                    else:
                        row["vlm_ok"] = False
                        row["vlm_msg"] = f"invalid_vlm_ans:{vlm_ans}"
                    if ctx.calls:
                        row["vlm_wall_s"] = ctx.calls[-1].get("wall_s")
                results.append(row)
                print(
                    f"[{ep_key} | {pert:12s}] bins={row['n_containers']:2d} tall={row['n_tall']} "
                    f"geo={'PASS' if geo_ok else 'FAIL'}({geo_msg}) "
                    + (f"vlm={'PASS' if row['vlm_ok'] else 'FAIL'}({row['vlm_msg']}, {row['vlm_wall_s']}s)" if row["vlm_ok"] is not None else ""),
                    flush=True,
                )

    (args.out / "gate_a_results.json").write_text(json.dumps(results, indent=2))
    n_geo = sum(1 for r in results if r["geo_ok"])
    vlm_rows = [r for r in results if r["vlm_ok"] is not None]
    n_vlm = sum(1 for r in vlm_rows if r["vlm_ok"])
    print(f"\nGATE A SUMMARY: geo={n_geo}/{len(results)}, vlm={n_vlm}/{len(vlm_rows)}")


if __name__ == "__main__":
    main()
