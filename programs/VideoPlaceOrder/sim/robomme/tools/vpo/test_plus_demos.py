#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay + Synthetic Perturbation + Real VLM Prompt Validation for VideoPlaceOrder."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import plus_geo as pg  # noqa: E402
from tasks import registry; from tasks import vpo_plus as vp  # noqa: E402
from tasks.answer_sheet import AnswerSheet, gripper_events  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vpo/demos/h5/record_dataset_VideoPlaceOrder.h5")


def _dec(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 1:
        return [_dec(x) for x in v.tolist()]
    return v


def _perturb_rgb(rgb: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    a = rgb.astype(np.float64)
    if kind == "none":
        return rgb
    if kind == "dim":
        return np.clip(a * 0.35, 0, 255).astype(np.uint8)
    if kind == "bright":
        return np.clip(a * 1.65 + 25.0, 0, 255).astype(np.uint8)
    if kind == "tint_warm":
        return np.clip(a * np.array([1.25, 0.85, 0.45]), 0, 255).astype(np.uint8)
    if kind == "tint_blue":
        return np.clip(a * np.array([0.45, 0.78, 1.35]), 0, 255).astype(np.uint8)
    if kind == "spot":
        H, W = a.shape[:2]
        v, u = np.mgrid[0:H, 0:W]
        gain = np.full((H, W), 0.35)
        for cu, cv, r in [(70, 90, 45), (185, 130, 50)]:
            gain += 1.45 * np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2.0 * r * r))
        return np.clip(a * gain[..., None], 0, 255).astype(np.uint8)
    return rgb


def _perturb_depth(depth: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind != "depth_noise":
        return depth
    # Add sigma=2mm Gaussian noise to valid depth (mm)
    d = depth.astype(np.float64)
    noise = rng.normal(0.0, 2.0, size=d.shape)
    return np.where(d > 50.0, np.clip(d + noise, 50.0, 5000.0), d).astype(depth.dtype)


def replay_one(g, ep_name: str, max_frames: int | None = 512, perturb: str = "none",
               use_vlm: bool = False, cache_dir: Path | None = None):
    t0 = time.time()
    rng = np.random.default_rng(42)
    setup = g["setup"]
    goal = _dec(setup["task_goal"][()])
    goal_s = goal[0] if isinstance(goal, list) else str(goal)
    K = np.asarray(setup["front_camera_intrinsic"][()], dtype=np.float64)
    ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n_demo = sum(bool(g[k]["info"]["is_video_demo"][()]) for k in ts_keys)

    if max_frames is not None and n_demo > max_frames:
        sample_idx = np.unique(np.round(np.linspace(0, n_demo - 1, max_frames)).astype(int))
    else:
        sample_idx = np.arange(n_demo, dtype=int)

    rgb_vid = np.stack([_perturb_rgb(g[ts_keys[t]]["obs"]["front_rgb"][()], perturb, rng) for t in sample_idx])
    depth_vid = np.stack([_perturb_depth(g[ts_keys[t]]["obs"]["front_depth"][()].squeeze(), perturb, rng) for t in sample_idx])
    eef_vid = np.stack([g[ts_keys[t]]["obs"]["eef_state"][()] for t in sample_idx]).astype(np.float64)
    grip_vid = np.stack([g[ts_keys[t]]["obs"]["gripper_state"][()] for t in sample_idx]).astype(np.float64)
    joints_vid = np.stack([g[ts_keys[t]]["obs"]["joint_state"][()] for t in sample_idx]).astype(np.float64)

    tg_ex = g[ts_keys[n_demo]]
    rgb_ex = _perturb_rgb(tg_ex["obs"]["front_rgb"][()], perturb, rng)
    depth_ex = _perturb_depth(tg_ex["obs"]["front_depth"][()].squeeze(), perturb, rng)
    w_rgb_ex = _perturb_rgb(tg_ex["obs"]["wrist_rgb"][()], perturb, rng)
    w_depth_ex = _perturb_depth(tg_ex["obs"]["wrist_depth"][()].squeeze(), perturb, rng)
    eef_ex = np.asarray(tg_ex["obs"]["eef_state"][()], dtype=np.float64)
    grip_ex = np.asarray(tg_ex["obs"]["gripper_state"][()], dtype=np.float64)
    joints_ex = np.asarray(tg_ex["obs"]["joint_state"][()], dtype=np.float64)
    ext = np.asarray(tg_ex["obs"]["front_camera_extrinsic"][()], dtype=np.float64)
    w_ext = np.asarray(tg_ex["obs"]["wrist_camera_extrinsic"][()], dtype=np.float64)
    wK = np.asarray(setup["wrist_camera_intrinsic"][()], dtype=np.float64)

    # Observed expert exec targets (cube picked and target slot dropped onto — from recorded EEF only, no GT!)
    ex_grips = np.array([g[k]["obs"]["gripper_state"][()][0] for k in ts_keys[n_demo:]])
    ex_eefs = np.array([g[k]["obs"]["eef_state"][()] for k in ts_keys[n_demo:]])
    ex_ev = gripper_events(ex_grips, closed=0.032, min_len=2)
    ex_grasp_t = [t for t, k in ex_ev if k == "grasp"][0]
    ex_rel_t = [t for t, k in ex_ev if k == "release"][-1]
    actual_cube_xy = ex_eefs[ex_grasp_t, :2]
    actual_slot_xy = ex_eefs[ex_rel_t, :2]

    logs = []
    sheet = None
    if use_vlm:
        sheet = AnswerSheet(effort="high", max_calls=6, max_seconds=420, timeout=110, retries=1,
                            cache_dir=cache_dir, log=logs.append)

    z_table = vp._estimate_table_z(K, ext, depth_ex)
    fds = vp.FastDepthScene(K, ext, z_table=z_table, H=rgb_ex.shape[0], W=rgb_ex.shape[1])
    req_col, req_ord = vp.parse_instruction(goal_s)

    fr0 = pg.Frame(rgb=rgb_vid[0], depth=depth_vid[0], extrinsic=ext, K=K,
                   q=joints_vid[0], eef=eef_vid[0], finger=float(grip_vid[0, 0]), cam="front", step=0)
    fr_ex = pg.Frame(rgb=rgb_ex, depth=depth_ex, extrinsic=ext, K=K,
                     q=joints_ex, eef=eef_ex, finger=float(grip_ex[0]), cam="front", step=0)
    fr_w = pg.Frame(rgb=w_rgb_ex, depth=w_depth_ex, extrinsic=w_ext, K=wK,
                    q=joints_ex, eef=eef_ex, finger=float(grip_ex[0]), cam="wrist", step=0)

    _, tgts0, cubes0, _ = vp.detect_scene_robust(fr0, white_balance=True)
    _, tgts_ex, cubes_ex, _ = vp.detect_scene_robust(fr_ex, white_balance=True)
    _, _, cubes_w, _ = vp.detect_scene_robust(fr_w, white_balance=True)

    pts_ex, valid_ex = fds.xyz(depth_ex)
    light_anom, light_why = vp.detect_lighting_anomaly(rgb_ex, pts_ex, valid_ex)
    ci_ex, cube_unc, cube_info = vp.match_cube_to_color(cubes_ex, cubes_w, req_col, light_anom, sheet, rgb_ex, logs.append)
    pred_cube_xy = np.asarray(cubes_ex[ci_ex].xy, dtype=float)
    slots0 = [np.asarray(t.xy, dtype=float) for t in tgts0]
    slots_ex = [np.asarray(t.xy, dtype=float) for t in tgts_ex]
    target_top_med = float(np.median([t.top for t in tgts_ex]))

    rep = vp.solve_conditioning_video(
        rgb_vid=rgb_vid, depth_vid=depth_vid, eef_vid=eef_vid, grip_vid=grip_vid,
        src_idx=sample_idx, fds=fds, slots0=slots0, slots_ex=slots_ex,
        cubes0=cubes0, cubes_ex=cubes_ex, target_cube_idx_ex=ci_ex,
        req_ord=req_ord, target_top_med=target_top_med, sheet=sheet, log=logs.append,
    )
    pred_slot_xy = slots_ex[rep["chosen_slot_ex"]] if 0 <= rep["chosen_slot_ex"] < len(slots_ex) else np.array([9.0, 9.0])
    cube_err = float(np.linalg.norm(pred_cube_xy - actual_cube_xy))
    slot_err = float(np.linalg.norm(pred_slot_xy - actual_slot_xy))
    ok = (cube_err < 0.030) and (slot_err < 0.030)
    return {
        "ep": ep_name, "max_frames": max_frames, "perturb": perturb, "use_vlm": use_vlm,
        "ok": ok, "cube_err_mm": round(cube_err * 1000, 1), "slot_err_mm": round(slot_err * 1000, 1),
        "n_swaps": rep["n_swaps"], "ambig": rep["ambiguous_windows"],
        "light_anom": light_anom, "cube_route": cube_info.get("route"),
        "vlm_stats": sheet.stats() if sheet else None,
        "wall_s": round(time.time() - t0, 2),
        "logs": logs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Run real high-effort VLM validation via broker")
    ap.add_argument("--out", default="<DEV_ROOT>/vpo/work/ana/gate_a")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = []
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys())
        # 1. Clean 512-frame replay (exact live Plus protocol)
        print("=== Gate A.1: Clean 512-frame replay (VLM off) ===")
        for ep in eps:
            r = replay_one(f[ep], ep, max_frames=512, perturb="none", use_vlm=False)
            results.append(r)
            print(f"  {ep}: ok={r['ok']} cube_err={r['cube_err_mm']}mm slot_err={r['slot_err_mm']}mm "
                  f"swaps={r['n_swaps']} ambig={r['ambig']} light_anom={r['light_anom']} wall={r['wall_s']}s")

        # 2. Synthetic appearance & depth perturbations at 512 frames
        print("\n=== Gate A.2: Perturbed 512-frame replay (VLM off) ===")
        for perturb in ("dim", "bright", "tint_warm", "tint_blue", "spot", "depth_noise"):
            for ep in eps:
                r = replay_one(f[ep], ep, max_frames=512, perturb=perturb, use_vlm=False)
                results.append(r)
                if not r["ok"]:
                    print(f"  FAIL {ep} {perturb}: cube_err={r['cube_err_mm']}mm slot_err={r['slot_err_mm']}mm "
                          f"swaps={r['n_swaps']} ambig={r['ambig']} route={r['cube_route']}")
            n_ok = sum(1 for r in results[-len(eps):] if r["ok"])
            print(f"  perturb={perturb:11s}: {n_ok}/{len(eps)} pass (mean slot_err={np.mean([r['slot_err_mm'] for r in results[-len(eps):]]):.1f}mm)")

        # 3. Real High-Effort VLM Prompt Validation (M4 step 4)
        if args.vlm:
            print("\n=== Gate A.3: Real High-Effort VLM Validation (effort=high via broker) ===")
            vlm_cases = [
                ("episode_2", 512, "none"),        # real Plus hard light_static_color -> cube VLM verify
                ("episode_1", 512, "tint_blue"),   # severe blue tint -> cube VLM verify
                ("episode_2", 256, "none"),        # coarse 256 frames -> swap VLM verify
            ]
            for ep, mf, pert in vlm_cases:
                r = replay_one(f[ep], ep, max_frames=mf, perturb=pert, use_vlm=True,
                               cache_dir=out / f"vlm_{ep}_{mf}_{pert}")
                results.append(r)
                print(f"  VLM {ep} mf={mf} pert={pert}: ok={r['ok']} cube_err={r['cube_err_mm']}mm "
                      f"slot_err={r['slot_err_mm']}mm route={r['cube_route']} vlm={r['vlm_stats']} wall={r['wall_s']}s")
                for ln in r["logs"]:
                    print(f"    {ln}")

    (out / "gate_a_results.json").write_text(json.dumps(results, indent=2, default=str))
    n_clean = sum(1 for r in results[:3] if r["ok"])
    n_pert = sum(1 for r in results[3:21] if r["ok"])
    print(f"\nGATE A SUMMARY: clean512={n_clean}/3, perturbed512={n_pert}/18")


if __name__ == "__main__":
    main()
