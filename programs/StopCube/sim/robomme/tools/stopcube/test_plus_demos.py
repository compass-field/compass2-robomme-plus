#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay + Appearance Stress + Live VLM Prompt Validation for StopCube."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from runtime import StepObs
from tasks import registry, plus_geo as pg
from tasks.stopcube_plus import (
    CubeTracker,
    VisitController,
    classify_scene_geo,
    compile_stopcube_vlm,
    measure_button_cap,
    parse_stop_instruction,
    refine_button_cap_wrist,
    unproject_depth,
)

H5_PATH = Path("<DEV_ROOT>/sc/demos/h5/record_dataset_StopCube.h5")
SKILL_DIR = HERE.parents[3] / "skills" / "sim" / "robomme" / "stopcube"


def _perturb_obs(rgb: np.ndarray, depth: np.ndarray, mode: str, rng: np.random.Generator):
    if mode == "clean":
        return rgb, depth
    r = rgb.astype(np.float32)
    d = depth.astype(np.float32)
    if mode == "dim":
        r = np.clip(r * 0.35, 0, 255)
    elif mode == "bright":
        r = np.clip(r * 1.7, 0, 255)
    elif mode == "grey":
        g = np.mean(r, axis=-1, keepdims=True)
        r = np.repeat(g, 3, axis=-1)
    elif mode == "tint_blue":
        r = np.clip(r * np.array([0.65, 0.85, 1.35]), 0, 255)
    elif mode == "depth_noise":
        d = d + rng.normal(0.0, 2.0, size=d.shape)
    return r.astype(np.uint8), d


def replay_episode(g, epk: str, lead_ticks: float = 3.0, perturb: str = "clean", run_vlm: bool = False,
                   out_dir: Path | None = None):
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    goal = g["setup/task_goal"][()][0]
    goal = goal.decode() if isinstance(goal, bytes) else str(goal)
    diff = g["setup/difficulty"][()]
    diff = diff.decode() if isinstance(diff, bytes) else str(diff)
    rng = np.random.default_rng(42)

    def make_obs(t: int) -> StepObs:
        obs = g[ts[t]]["obs"]
        rgb, depth = _perturb_obs(
            np.asarray(obs["front_rgb"][()], dtype=np.uint8),
            np.asarray(obs["front_depth"][()], dtype=float).squeeze(),
            perturb, rng,
        )
        eef = np.asarray(obs["eef_state"][()], dtype=float)
        grip = float(np.asarray(obs["gripper_state"][()], dtype=float).ravel()[0])
        return StepObs(
            step=t, p=eef[:3], rpy=eef[3:6],
            q=np.asarray(obs["joint_state"][()], dtype=float),
            finger=grip, cmd_gripper=1.0 if grip > 0.02 else -1.0,
            rgb=rgb, wrist=np.asarray(obs["wrist_rgb"][()], dtype=np.uint8),
            depth=depth, extrinsic=np.asarray(obs["front_camera_extrinsic"][()], dtype=float),
            wrist_depth=np.asarray(obs["wrist_depth"][()], dtype=float).squeeze(),
            wrist_extrinsic=np.asarray(obs["wrist_camera_extrinsic"][()], dtype=float),
            wrist_K=np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float),
        )

    o0 = make_obs(0)
    inst = parse_stop_instruction(goal)
    sc0 = pg.detect(pg.frame_from_obs(o0, "front"))
    table_z = float(sc0.plane[2])
    Pw0, _, _ = unproject_depth(o0.depth, o0.extrinsic, z_range=(table_z + 0.004, table_z + 0.12))
    geo = classify_scene_geo(sc0, Pw0, inst)
    assert geo["button"] is not None and geo["target"] is not None and geo["cube"] is not None, f"{epk} ({perturb}): incomplete geo!"

    vlm_ans = None
    vlm_calls = []
    if run_vlm:
        vlm_out = out_dir / f"vlm_{epk}_{perturb}" if out_dir else None
        vlm_ans = compile_stopcube_vlm(
            o0.rgb, sc0.objects, goal, SKILL_DIR, vlm_out, vlm_calls,
            log=lambda m: print("  [VLM]", m), effort="high", timeout=110, max_calls=2,
        )

    cap_xy, cap_top, _ = measure_button_cap(Pw0, np.asarray(geo["button"].xy), table_z)
    tgt_xy = np.asarray(geo["target"].xy, dtype=float)
    tgt_top = float(geo["target"].top)
    tgt_r = float(np.clip(np.sqrt(max(geo["target"].area, 1e-4) / math.pi), 0.016, 0.055))
    cube_xy0 = np.asarray(geo["cube"].xy, dtype=float)
    cube_top = float(geo["cube"].top)

    tracker = CubeTracker(cube_xy0, cube_top, tgt_top, table_z, cap_xy, o0.rgb)
    visits = VisitController(inst["visit_count"], tgt_xy, tgt_r, press_lead_ticks=lead_ticks)
    visits.update(0, cube_xy0)

    cube_path = [cube_xy0.copy()]
    fire_step = None
    fire_info = None
    wrist_shift_mm = None

    for t in range(1, n):
        ot = make_obs(t)
        cxy, seen = tracker.update(ot, t, btn_xy=cap_xy, tgt_top=tgt_top)
        cube_path.append(cxy.copy())
        visits.update(t, cxy)
        # Test wrist refinement at mid-demo hover frame
        if wrist_shift_mm is None and t == min(45, n - 10):
            ref = refine_button_cap_wrist(ot, cap_xy, cap_top)
            if ref is not None:
                wrist_shift_mm = round(float(np.linalg.norm(ref[0] - cap_xy) * 1000.0), 2)
        if fire_step is None:
            do_fire, pinfo = visits.should_press(tracker, lead_ticks=lead_ticks)
            if do_fire:
                fire_step = t
                fire_info = pinfo

    cube_path = np.array(cube_path)
    if fire_step is None and visits.armed:
        _, last_info = visits.should_press(tracker, lead_ticks=lead_ticks)
        if last_info.get("d_best", 9.0) <= visits.d_trigger and last_info.get("u_best", 99.0) <= lead_ticks + 2.0:
            fire_step = int(round((n - 1) + max(0.0, last_info["u_best"] - lead_ticks)))
            fire_info = dict(last_info, why="post_demo_exact_tick")
    # Compute true stopping distance at t_hit = fire_step + lead_ticks!
    stop_err_m = None
    t_hit = None
    if fire_step is not None:
        t_hit = fire_step + lead_ticks
        if t_hit <= n - 1:
            t0 = int(math.floor(t_hit))
            t1 = min(n - 1, t0 + 1)
            frac = t_hit - t0
            p_hit = (1.0 - frac) * cube_path[t0] + frac * cube_path[t1]
            stop_err_m = float(np.linalg.norm(p_hit - tgt_xy))
        else:
            # Extrapolate 1-2 ticks past last recorded observation (since obs[n-1] precedes final action!)
            v_end = cube_path[-1] - cube_path[-2]
            p_hit = cube_path[-1] + (t_hit - (n - 1)) * v_end
            stop_err_m = float(np.linalg.norm(p_hit - tgt_xy))

    oracle_last_eef = np.asarray(g[ts[-1]]["obs/eef_state"][()][:2], dtype=float)
    cap_vs_oracle_mm = round(float(np.linalg.norm(cap_xy - oracle_last_eef) * 1000.0), 1)
    # Note: visits counted across whole demo; on final visit, if demo terminated just before center, count may be N-1 or N
    # What matters: fire_step occurred during the final approach (armed=True -> visits==N-1!) and stop_err_m < tgt_r!
    ok = (
        tracker.total_unseen == 0
        and fire_step is not None
        and stop_err_m is not None
        and stop_err_m <= max(0.025, tgt_r)
    )
    if run_vlm and vlm_ans is not None:
        vlm_ok = (
            vlm_ans.get("confident") is True
            and vlm_ans.get("visit_count") == inst["visit_count"]
            and vlm_ans.get("button_id") == geo["button"].id
            and vlm_ans.get("target_id") == geo["target"].id
            and vlm_ans.get("cube_id") == geo["cube"].id
        )
    else:
        vlm_ok = None

    return {
        "ep": epk, "diff": diff, "perturb": perturb, "goal_n": inst["visit_count"],
        "n_frames": n, "visits_counted": len(visits.visits),
        "visit_steps": [v["enter_step"] for v in visits.visits],
        "unseen": tracker.total_unseen, "rgb_fb": tracker.fallback_rgb_hits,
        "fire_step": fire_step, "t_hit": None if t_hit is None else round(t_hit, 2),
        "stop_err_mm": None if stop_err_m is None else round(stop_err_m * 1000.0, 1),
        "tgt_r_mm": round(tgt_r * 1000.0, 1),
        "cap_vs_oracle_mm": cap_vs_oracle_mm, "wrist_shift_mm": wrist_shift_mm,
        "ok": ok, "vlm_ok": vlm_ok, "vlm_ans": vlm_ans, "fire_info": fire_info,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=float, default=3.0)
    ap.add_argument("--vlm", action="store_true", help="Also run real offline VLM validation via broker")
    ap.add_argument("--out", type=Path, default=Path("<DEV_ROOT>/sc/work/ana/gate_a"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    with h5py.File(H5_PATH, "r") as f:
        for epk in sorted(f.keys()):
            for pert in ("clean", "dim", "bright", "grey", "tint_blue", "depth_noise"):
                r = replay_episode(
                    f[epk], epk, lead_ticks=args.lead, perturb=pert,
                    run_vlm=(args.vlm and pert == "clean"), out_dir=args.out,
                )
                results.append(r)
                print(
                    f"[{('PASS' if r['ok'] else 'FAIL')}] {r['ep']} ({r['diff']:6s}) {r['perturb']:11s}: "
                    f"N={r['goal_n']} visits={r['visits_counted']} fire@{r['fire_step']}->hit@{r['t_hit']} "
                    f"stop_err={r['stop_err_mm']}mm (tgt_r={r['tgt_r_mm']}mm) unseen={r['unseen']} "
                    f"wrist_shift={r['wrist_shift_mm']}mm"
                    + (f" VLM_OK={r['vlm_ok']}" if r["vlm_ok"] is not None else "")
                )

        # Extra VLM stress test: non-canonical instruction phrasing on ep2 (blue-white ring!)
        if args.vlm:
            print("\n--- Extra VLM stress test: non-canonical phrasing + ring_colors ---")
            g = f["episode_2"]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            obs0 = g[ts[0]]["obs"]
            fr0 = pg.frame_from_h5(g[ts[0]], "front", 0)
            sc0 = pg.detect(fr0)
            tricky_goal = "after the cube passes over the blue target ring six times, press the button to stop it on the next visit"
            calls = []
            ans = compile_stopcube_vlm(
                np.asarray(obs0["front_rgb"][()], dtype=np.uint8), sc0.objects, tricky_goal,
                SKILL_DIR, args.out / "vlm_tricky_ep2", calls,
                log=lambda m: print("  [VLM-TRICKY]", m), effort="high", timeout=110, max_calls=2,
            )
            tricky_ok = isinstance(ans, dict) and ans.get("visit_count") == 7 and ans.get("confident") is True
            print(f"[{'PASS' if tricky_ok else 'FAIL'}] VLM tricky phrasing (expected visit_count=7): got {ans}")
            results.append({"ep": "vlm_tricky_ep2", "ok": tricky_ok, "vlm_ans": ans})

    (args.out / "gate_a.json").write_text(json.dumps(results, indent=2))
    n_pass = sum(1 for r in results if r["ok"])
    print(f"\nGate A summary: {n_pass}/{len(results)} passed")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
