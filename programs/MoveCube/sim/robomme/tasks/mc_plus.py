"""MoveCube RoboMME-Plus task entry point (COMPASS2-High)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tasks.mc_field import MoveCubeField
from tasks.mc_perception import parse_scene
from tasks.mc_video import analyze_conditioning_video, build_candidates, verify_with_vlm
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="MoveCube",
    build_plus="tasks.mc_plus:build_plus",
    skill="mc",
    injector="tools.mc.inject:make",
    opts={"max_model_calls": 6, "vlm_effort": "high", "vlm_timeout": 110, "proactive_vlm": True, "reserve_steps": 140},
)


def _load_demo_frames(dump_dir: Path, p0: dict, ep) -> dict:
    """Load conditioning video arrays from ctx.dump/demo.npz (written by plus_episode.write_layout_dump).

    Note: write_layout_dump appends `reset` as the final entry of demo.npz, so conditioning video
    frames are [:-1]. Front camera is fixed (extrinsic = p0['extrinsic']). If `eef` contains NaNs,
    reconstruct TCP pose from `joints` via ep.kin.fk_pose.
    """
    npz_path = dump_dir / "demo.npz"
    if not npz_path.exists():
        return {}
    data = np.load(npz_path, allow_pickle=False)
    n_all = len(data["rgb"])
    # Exclude the appended reset frame when video frames exist
    sl = slice(0, n_all - 1) if n_all > 1 else slice(0, n_all)
    rgb = data["rgb"][sl]
    T = len(rgb)
    depth = data["depth"][sl] if "depth" in data else None
    front_ext = np.asarray(p0["extrinsic"], dtype=float)
    ext = np.broadcast_to(front_ext[None, :, :], (T, 3, 4)).copy()

    # Finger opening: `gripper` shape (N, 2) in demo.npz
    if "gripper" in data:
        g = np.asarray(data["gripper"][sl], dtype=float)
        finger = np.nanmean(g, axis=1) if g.ndim == 2 else g.reshape(-1)
    elif "finger" in data:
        finger = np.asarray(data["finger"][sl], dtype=float).reshape(-1)
    else:
        finger = np.full(T, 0.04, dtype=float)

    # EEF pose: reconstruct from FK if NaNs present
    eef = np.asarray(data["eef"][sl], dtype=float).copy() if "eef" in data else np.full((T, 6), np.nan)
    joints = np.asarray(data["joints"][sl], dtype=float) if "joints" in data else None
    if joints is not None and ep is not None and hasattr(ep, "kin"):
        for t in range(T):
            if np.isnan(eef[t]).any() and not np.isnan(joints[t]).any():
                pos, quat = ep.kin.fk_pose(joints[t])
                pos_w = pos + ep.kin.offset
                rpy = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz", degrees=False)
                eef[t, :3] = pos_w
                eef[t, 3:6] = rpy

    # Timestamps from src_index (at 20 Hz, handles <=512 subsampling!)
    if "src_index" in data:
        src_idx = np.asarray(data["src_index"][sl], dtype=float)
        # Ensure strictly non-decreasing timestamps
        ts_s = src_idx / 20.0
        if len(ts_s) > 1 and float(ts_s[-1] - ts_s[0]) <= 0:
            ts_s = np.arange(T, dtype=float) / 20.0
    else:
        ts_s = np.arange(T, dtype=float) / 20.0

    return {
        "rgb": rgb,
        "depth": depth,
        "extrinsic": ext,
        "eef": eef,
        "finger": finger,
        "joints": joints,
        "timestamps": ts_s,
    }


def build_plus(ctx):
    if os.environ.get("COMPASS_VARIANT", "") == "policy":
        ctx.log("mc: COMPASS_VARIANT=policy -> bare policy arm")
        return None

    p0 = ctx.reset
    K_front = p0.get("intrinsics")
    K_wrist = p0.get("wrist_intrinsics")
    exec_scene = parse_scene(
        p0.get("rgb"), p0.get("depth"), p0.get("extrinsic"),
        p0.get("wrist"), p0.get("wrist_depth"), p0.get("wrist_extrinsic"),
        K_front=K_front, K_wrist=K_wrist,
    )
    candidates = build_candidates(exec_scene)
    demo_frames = _load_demo_frames(ctx.dump, p0, ctx.episode)
    va = analyze_conditioning_video(demo_frames, exec_scene, K_front=K_front, K_wrist=K_wrist)

    ctx.log(
        f"mc compile: is_plus={exec_scene.is_plus} kin_method={va.method} conf={va.confidence:.2f} "
        f"margin_ok={va.margin_ok} vid_T={len(demo_frames.get('rgb', []))} "
        f"cands={[(c.cid, c.kind) for c in candidates]} "
        f"cube={np.round(exec_scene.cube_xy,3).tolist() if exec_scene.cube_xy is not None else None} "
        f"targ={np.round(exec_scene.target_xy,3).tolist() if exec_scene.target_xy is not None else None}"
    )

    # Proactive high-effort VLM verification on Plus scenes OR whenever evidence self-check is uncertain!
    need_vlm = bool(ctx.opts.get("proactive_vlm", True)) and (
        exec_scene.is_plus or (not va.margin_ok) or bool(exec_scene.warnings)
    )
    if need_vlm and ctx.skill is not None and demo_frames.get("rgb") is not None:
        va = verify_with_vlm(
            ctx.dump, ctx.skill, demo_frames,
            p0.get("rgb"), p0.get("extrinsic"), p0.get("wrist"), p0.get("wrist_extrinsic"),
            exec_scene, candidates, va, ctx.calls, ctx.log,
            K_front=K_front, K_wrist=K_wrist,
            effort=str(ctx.opts.get("vlm_effort", "high")),
            timeout=int(ctx.opts.get("vlm_timeout", 110)),
            max_calls=ctx.max_calls,
        )

    # Bind execution tool / ball / cue candidate
    bound = None
    if va.selected_candidate_id is not None:
        bound = next((c for c in candidates if c.cid == va.selected_candidate_id), None)
    if bound is None:
        bound = next((c for c in candidates if c.kind == va.method), None)
    if bound is None and va.method == "peg_push":
        bound = next((c for c in candidates if c.kind == "orig_peg"), None)

    ctx.log(f"mc final plan: method={va.method} bound={bound.desc if bound else None} vlm={va.vlm_used}")
    return MoveCubeField(ctx, exec_scene, va, candidates, bound, K_front=K_front, K_wrist=K_wrist)
