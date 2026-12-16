#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay Test for MoveCube (0 starts).

Tests perception, candidate binding, conditioning-video classification, physics priors,
synthetic appearance perturbations, and live high-effort VLM prompt validation across
all 5 released MoveCube Plus H5 demos.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks.mc_perception import parse_scene
from tasks.mc_video import analyze_conditioning_video, build_candidates, verify_with_vlm

H5_PATH = Path("<DEV_ROOT>/mc/demos/h5/record_dataset_MoveCube.h5")
SKILL_DIR = Path(__file__).resolve().parents[4] / "skills" / "sim" / "robomme" / "mc"


def perturb_rgb(rgb: np.ndarray, mode: str) -> np.ndarray:
    x = rgb.astype(float)
    if mode == "none":
        return rgb
    if mode == "dim":
        return np.clip(x * 0.45, 0, 255).astype(np.uint8)
    if mode == "bright":
        return np.clip(x * 1.45 + 20, 0, 255).astype(np.uint8)
    if mode == "warm":
        return np.clip(x * np.array([1.22, 1.0, 0.72]), 0, 255).astype(np.uint8)
    if mode == "cool":
        return np.clip(x * np.array([0.75, 0.98, 1.25]), 0, 255).astype(np.uint8)
    if mode == "low_contrast":
        return np.clip((x - 128.0) * 0.55 + 128.0, 0, 255).astype(np.uint8)
    return rgb


def load_demo_dict(g, demo_ts, pert="none"):
    # Subsample up to 256 frames (matching Plus <=512 sampling while fast offline)
    if len(demo_ts) > 256:
        pick = np.linspace(0, len(demo_ts) - 1, 256, dtype=int)
        sel = [demo_ts[i] for i in pick]
    else:
        sel = demo_ts
    rgb = np.array([perturb_rgb(g[f"timestep_{i}/obs/front_rgb"][()], pert) for i in sel])
    depth = np.array([g[f"timestep_{i}/obs/front_depth"][()][..., 0] for i in sel])
    ext = np.array([g[f"timestep_{i}/obs/front_camera_extrinsic"][()] for i in sel], dtype=float)
    wrist = np.array([perturb_rgb(g[f"timestep_{i}/obs/wrist_rgb"][()], pert) for i in sel])
    wdepth = np.array([g[f"timestep_{i}/obs/wrist_depth"][()][..., 0] for i in sel])
    wext = np.array([g[f"timestep_{i}/obs/wrist_camera_extrinsic"][()] for i in sel], dtype=float)
    eef = np.array([g[f"timestep_{i}/obs/eef_state"][()] for i in sel], dtype=float)
    finger = np.array([float(np.mean(g[f"timestep_{i}/obs/gripper_state"][()])) for i in sel], dtype=float)
    ts_s = np.array([float(i) / 20.0 for i in sel], dtype=float)
    return dict(rgb=rgb, depth=depth, extrinsic=ext, wrist=wrist, wrist_depth=wdepth,
                wrist_extrinsic=wext, eef=eef, finger=finger, timestamps=ts_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Run live high-effort VLM prompt validation")
    ap.add_argument("--perturb", action="store_true", help="Also run appearance perturbation suite")
    ap.add_argument("--out", type=Path, default=Path("<DEV_ROOT>/mc/work/ana/gate_a"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    modes = ["none"] + (["dim", "bright", "warm", "cool", "low_contrast"] if args.perturb else [])
    results = []
    exc_count = 0

    with h5py.File(H5_PATH, "r") as f:
        for mode in modes:
            print(f"\n================ GATE A (perturb={mode}, vlm={args.vlm and mode in ('none', 'dim')}) ================")
            for epk in sorted(f.keys()):
                g = f[epk]
                var = g["setup/variant"][()].decode() if isinstance(g["setup/variant"][()], bytes) else str(g["setup/variant"][()])
                Kf = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
                Kw = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
                ts = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestep_"))
                demo_ts = [i for i in ts if bool(g[f"timestep_{i}/info/is_video_demo"][()])]
                exec_ts = [i for i in ts if not bool(g[f"timestep_{i}/info/is_video_demo"][()])]
                try:
                    t0 = time.time()
                    demo_dict = load_demo_dict(g, demo_ts, pert=mode)
                    o0 = g[f"timestep_{exec_ts[0]}/obs"]
                    frgb = perturb_rgb(o0["front_rgb"][()], mode)
                    wrgb = perturb_rgb(o0["wrist_rgb"][()], mode)
                    fdep = o0["front_depth"][()][..., 0]
                    wdep = o0["wrist_depth"][()][..., 0]
                    fext = np.asarray(o0["front_camera_extrinsic"][()], dtype=float)
                    wext = np.asarray(o0["wrist_camera_extrinsic"][()], dtype=float)

                    exec_scene = parse_scene(frgb, fdep, fext, wrgb, wdep, wext, Kf, Kw)
                    cands = build_candidates(exec_scene)
                    va = analyze_conditioning_video(demo_dict, exec_scene, Kf, Kw)

                    # Find actual exec grasp position from H5 for quantitative binding verification!
                    exec_ja = np.array([g[f"timestep_{i}/action/joint_action"][()] for i in exec_ts])
                    exec_eef = np.array([g[f"timestep_{i}/obs/eef_state"][()] for i in exec_ts])
                    c_idx = next((r for r in range(1, len(exec_ts)) if exec_ja[r, -1] < 0 and exec_ja[r - 1, -1] > 0), 0)
                    actual_grasp_xy = exec_eef[c_idx, :2]

                    calls = []
                    if args.vlm and mode in ("none", "dim"):
                        va = verify_with_vlm(
                            args.out / f"{mode}_{epk}", SKILL_DIR, demo_dict,
                            frgb, fext, wrgb, wext, exec_scene, cands, va, calls,
                            log=lambda m: print("   ", m), K_front=Kf, K_wrist=Kw,
                            effort="high", timeout=110, max_calls=6,
                        )

                    # Resolve bound candidate xy
                    bound = None
                    if va.selected_candidate_id is not None:
                        bound = next((c for c in cands if c.cid == va.selected_candidate_id), None)
                    if bound is None:
                        bound = next((c for c in cands if c.kind == va.method), None)
                    grasp_err = float(np.linalg.norm(bound.xy - actual_grasp_xy)) if bound is not None else 9.99

                    ok_method = (va.method == var)
                    ok_bind = (grasp_err < 0.035)
                    ok_ct = (exec_scene.cube_xy is not None and exec_scene.target_xy is not None)
                    dt = time.time() - t0
                    print(f"  {epk} ({var:5s}): pred={va.method:5s} ok_m={ok_method} bind_err={grasp_err*100:.1f}cm ok_b={ok_bind} ok_ct={ok_ct} vlm={va.vlm_used} ({dt:.1f}s) cands={[(c.cid, c.kind) for c in cands]}")
                    results.append({
                        "mode": mode, "ep": epk, "true": var, "pred": va.method,
                        "ok_method": ok_method, "ok_bind": ok_bind, "ok_ct": ok_ct,
                        "grasp_err_m": round(grasp_err, 4), "vlm_used": va.vlm_used,
                        "vlm_wall_s": calls[0]["wall_s"] if calls else 0.0,
                        "vlm_ans": va.vlm_result,
                        "reasons": va.reasons,
                    })
                except Exception as exc:
                    exc_count += 1
                    import traceback
                    traceback.print_exc()
                    results.append({"mode": mode, "ep": epk, "true": var, "error": repr(exc)})

    (args.out / "gate_a_results.json").write_text(json.dumps(results, indent=1))
    n_tot = len(results)
    n_ok = sum(1 for r in results if r.get("ok_method") and r.get("ok_bind") and r.get("ok_ct"))
    print(f"\nGATE A SUMMARY: {n_ok}/{n_tot} full pass (method+bind+cube/target), exceptions={exc_count}")


if __name__ == "__main__":
    main()
