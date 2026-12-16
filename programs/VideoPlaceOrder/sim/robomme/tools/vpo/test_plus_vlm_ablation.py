#!/usr/bin/env python3
"""Offline VLM-on vs VLM-off ablation on genuinely ambiguous Plus-demo stress cases (0 GPU, 0 starts)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import registry  # noqa: E402
from tasks import plus_geo as pg  # noqa: E402
from tasks import vpo_plus as vp  # noqa: E402
from tasks.answer_sheet import AnswerSheet, gripper_events  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vpo/demos/h5/record_dataset_VideoPlaceOrder.h5")


def _dec(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 1:
        return [_dec(x) for x in v.tolist()]
    return v


def run_case(g, ep_name: str, max_frames: int, occlude_post_drop: bool, extreme_cast: bool, use_vlm: bool, cache_dir: Path):
    t0 = time.time()
    setup = g["setup"]
    goal = _dec(setup["task_goal"][()])
    goal_s = goal[0] if isinstance(goal, list) else str(goal)
    K = np.asarray(setup["front_camera_intrinsic"][()], dtype=np.float64)
    ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n_demo = sum(bool(g[k]["info"]["is_video_demo"][()]) for k in ts_keys)
    sample_idx = np.unique(np.round(np.linspace(0, n_demo - 1, min(max_frames, n_demo))).astype(int))

    def _cast(rgb):
        if not extreme_cast:
            return rgb
        a = rgb.astype(np.float64)
        # Strong yellow-orange cast that makes blue look dark grey/purple to simple RGB heuristics, while still visually blue to VLM!
        return np.clip(a * np.array([1.35, 1.10, 0.50]) + np.array([20, 12, 0]), 0, 255).astype(np.uint8)

    rgb_vid = np.stack([_cast(g[ts_keys[t]]["obs"]["front_rgb"][()]) for t in sample_idx])
    depth_vid = np.stack([g[ts_keys[t]]["obs"]["front_depth"][()].squeeze() for t in sample_idx])
    eef_vid = np.stack([g[ts_keys[t]]["obs"]["eef_state"][()] for t in sample_idx]).astype(np.float64)
    grip_vid = np.stack([g[ts_keys[t]]["obs"]["gripper_state"][()] for t in sample_idx]).astype(np.float64)
    joints_vid = np.stack([g[ts_keys[t]]["obs"]["joint_state"][()] for t in sample_idx]).astype(np.float64)

    tg_ex = g[ts_keys[n_demo]]
    rgb_ex = _cast(tg_ex["obs"]["front_rgb"][()])
    depth_ex = tg_ex["obs"]["front_depth"][()].squeeze()
    eef_ex = np.asarray(tg_ex["obs"]["eef_state"][()], dtype=np.float64)
    grip_ex = np.asarray(tg_ex["obs"]["gripper_state"][()], dtype=np.float64)
    joints_ex = np.asarray(tg_ex["obs"]["joint_state"][()], dtype=np.float64)
    ext = np.asarray(tg_ex["obs"]["front_camera_extrinsic"][()], dtype=np.float64)

    # Inject synthetic arm-occlusion band over the middle of the table during post-drop swaps (only depth occluded!)
    if occlude_post_drop:
        # Corrupt depth in a 30x30 patch on frames > 60% of video to simulate arm hanging over slot area
        depth_vid = depth_vid.copy()
        depth_vid[len(depth_vid) // 2:, 75:115, 105:145] = 400  # 40cm from camera = high arm!

    ex_grips = np.array([g[k]["obs"]["gripper_state"][()][0] for k in ts_keys[n_demo:]])
    ex_eefs = np.array([g[k]["obs"]["eef_state"][()] for k in ts_keys[n_demo:]])
    ex_ev = gripper_events(ex_grips, closed=0.032, min_len=2)
    actual_cube_xy = ex_eefs[[t for t, k in ex_ev if k == "grasp"][0], :2]
    actual_slot_xy = ex_eefs[[t for t, k in ex_ev if k == "release"][-1], :2]

    logs = []
    sheet = AnswerSheet(effort="high", max_calls=6, max_seconds=420, timeout=110, retries=1,
                        cache_dir=cache_dir, log=logs.append) if use_vlm else None
    z_table = vp._estimate_table_z(K, ext, depth_ex)
    fds = vp.FastDepthScene(K, ext, z_table=z_table, H=rgb_ex.shape[0], W=rgb_ex.shape[1])
    req_col, req_ord = vp.parse_instruction(goal_s)
    fr0 = pg.Frame(rgb=rgb_vid[0], depth=depth_vid[0], extrinsic=ext, K=K,
                   q=joints_vid[0], eef=eef_vid[0], finger=float(grip_vid[0, 0]), cam="front", step=0)
    fr_ex = pg.Frame(rgb=rgb_ex, depth=depth_ex, extrinsic=ext, K=K,
                     q=joints_ex, eef=eef_ex, finger=float(grip_ex[0]), cam="front", step=0)
    _, tgts0, cubes0, _ = vp.detect_scene_robust(fr0, white_balance=True)
    _, tgts_ex, cubes_ex, _ = vp.detect_scene_robust(fr_ex, white_balance=True)
    pts_ex, valid_ex = fds.xyz(depth_ex)
    light_anom, _ = vp.detect_lighting_anomaly(rgb_ex, pts_ex, valid_ex)
    ci_ex, _, cube_info = vp.match_cube_to_color(cubes_ex, [], req_col, light_anom, sheet, rgb_ex, logs.append)
    slots0 = [np.asarray(t.xy, dtype=float) for t in tgts0]
    slots_ex = [np.asarray(t.xy, dtype=float) for t in tgts_ex]
    rep = vp.solve_conditioning_video(
        rgb_vid=rgb_vid, depth_vid=depth_vid, eef_vid=eef_vid, grip_vid=grip_vid,
        src_idx=sample_idx, fds=fds, slots0=slots0, slots_ex=slots_ex,
        cubes0=cubes0, cubes_ex=cubes_ex, target_cube_idx_ex=ci_ex,
        req_ord=req_ord, target_top_med=float(np.median([t.top for t in tgts_ex])),
        sheet=sheet, log=logs.append,
    )
    pred_cube_xy = np.asarray(cubes_ex[ci_ex].xy, dtype=float)
    pred_slot_xy = slots_ex[rep["chosen_slot_ex"]]
    ok = (float(np.linalg.norm(pred_cube_xy - actual_cube_xy)) < 0.03) and (float(np.linalg.norm(pred_slot_xy - actual_slot_xy)) < 0.03)
    return {
        "ok": ok, "cube_err_mm": round(float(np.linalg.norm(pred_cube_xy - actual_cube_xy)) * 1000, 1),
        "slot_err_mm": round(float(np.linalg.norm(pred_slot_xy - actual_slot_xy)) * 1000, 1),
        "calls": sheet.calls if sheet else 0, "wall_s": round(time.time() - t0, 1),
        "ambig": rep["ambiguous_windows"], "vlm_swap_calls": rep["vlm_swap_calls"],
    }


def main():
    out = Path("<DEV_ROOT>/vpo/work/ana/vlm_ablation")
    out.mkdir(parents=True, exist_ok=True)
    cases = [
        ("ep2_256f", "episode_2", 256, False, False),
        ("ep2_256f_cast", "episode_2", 256, False, True),
        ("ep2_512f_occ", "episode_2", 512, True, False),
        ("ep1_512f_occ", "episode_1", 512, True, True),
    ]
    rows = []
    with h5py.File(H5_PATH, "r") as f:
        for name, ep, mf, occ, cast in cases:
            r_off = run_case(f[ep], ep, mf, occ, cast, use_vlm=False, cache_dir=out / f"{name}_off")
            r_on = run_case(f[ep], ep, mf, occ, cast, use_vlm=True, cache_dir=out / f"{name}_on")
            rows.append({"case": name, "vlm_off": r_off, "vlm_on": r_on})
            print(f"  {name:16s} | VLM-OFF: ok={str(r_off['ok']):5s} slot_err={r_off['slot_err_mm']:5.1f}mm "
                  f"| VLM-ON: ok={str(r_on['ok']):5s} slot_err={r_on['slot_err_mm']:5.1f}mm calls={r_on['calls']} wall={r_on['wall_s']}s")
    n_off = sum(1 for r in rows if r["vlm_off"]["ok"])
    n_on = sum(1 for r in rows if r["vlm_on"]["ok"])
    print(f"\nABLATION SUMMARY: VLM-OFF={n_off}/{len(rows)} vs VLM-ON={n_on}/{len(rows)}")
    (out / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
