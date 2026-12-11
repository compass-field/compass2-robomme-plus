"""Offline appearance, lighting, depth-noise, and occlusion stress on the 3 Plus demos (0 starts)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import vus_tracker as vt

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmaskSwap.h5")


def h5_to_pkt(g, idx):
    o = g["obs"]
    return {
        "rgb": np.asarray(o["front_rgb"][()]).copy(),
        "wrist": np.asarray(o["wrist_rgb"][()]).copy(),
        "depth": np.asarray(o["front_depth"][()], dtype=float).copy(),
        "wrist_depth": np.asarray(o["wrist_depth"][()], dtype=float).copy(),
        "extrinsic": np.asarray(o["front_camera_extrinsic"][()], dtype=float),
        "wrist_extrinsic": np.asarray(o["wrist_camera_extrinsic"][()], dtype=float),
        "joints": np.asarray(o["joint_state"][()], dtype=float),
        "eef": np.asarray(o["eef_state"][()], dtype=float),
        "finger": float(np.asarray(o["gripper_state"][()]).ravel()[0]),
        "src_index": idx,
    }


def apply_stress(pkt, mode: str, rng):
    p = dict(pkt)
    for k in ("rgb", "wrist"):
        a = p[k].astype(np.float32)
        if mode == "dim":
            a *= 0.35
        elif mode == "bright":
            a = a * 1.4 + 25.0
        elif mode == "tint_warm":
            a *= np.array([1.2, 0.85, 0.55], dtype=np.float32)
        elif mode == "tint_blue":
            a *= np.array([0.55, 0.85, 1.25], dtype=np.float32)
        elif mode == "low_contrast":
            a = 128.0 + 0.40 * (a - 128.0)
        elif mode == "grey_bins":
            # Turn white containers grey in both views
            m = (a.min(-1) > 180) & ((a.max(-1) - a.min(-1)) < 25)
            a[m] *= 0.45
        p[k] = np.clip(a, 0, 255).astype(np.uint8)
    if mode == "depth_noise":
        for dk in ("depth", "wrist_depth"):
            d = p[dk].copy()
            v = d > 0
            d[v] = np.maximum(100.0, d[v] + rng.normal(0.0, 2.0, size=v.sum()))
            p[dk] = d
    if mode == "crop_front" and p["src_index"] < 38:
        # Black out half of front view during early cube phase (wrist still sees!)
        p["rgb"][:, :128] = 0
        p["depth"][:, :128] = 0
    return p


def main():
    f = h5py.File(H5_PATH, "r")
    modes = ["baseline", "dim", "tint_warm", "tint_blue", "low_contrast", "grey_bins", "depth_noise", "crop_front"]
    rng = np.random.default_rng(123)
    results = []
    exceptions = 0

    for ep_name in sorted(f.keys()):
        e = f[ep_name]
        goal = e["setup"]["task_goal"][()]
        if isinstance(goal, (bytes, np.bytes_)):
            goal = goal.decode()
        elif isinstance(goal, np.ndarray):
            goal = str(goal.tolist()[0] if goal.ndim else goal.item())
        if goal.startswith("[b"):
            goal = ast.literal_eval(goal)[0].decode()
        ts = sorted([int(k.split("_")[1]) for k in e.keys() if k.startswith("timestep_")])
        n = len(ts)
        nv = sum(bool(e[f"timestep_{t}/info/is_video_demo"][()]) for t in ts)

        # Expert grasp targets
        grips = np.array([float(np.mean(e[f"timestep_{t}/obs/gripper_state"])) for t in range(nv, n)])
        eefs = np.array([np.array(e[f"timestep_{t}/obs/eef_state"], dtype=float) for t in range(nv, n)])
        sgs = [e[f"timestep_{t}/info/simple_subgoal"][()].decode() for t in range(nv, n)]
        expert_picks = [(ex, sgs[ex], eefs[ex, :2].copy())
                        for ex in range(1, len(grips)) if grips[ex - 1] > 0.025 and grips[ex] <= 0.025]

        sample_idx = np.unique(np.round(np.linspace(0, nv - 1, 512)).astype(int))
        raw_vid = [h5_to_pkt(e[f"timestep_{int(i)}"], int(i)) for i in sample_idx]
        raw_reset = h5_to_pkt(e[f"timestep_{nv}"], nv)
        raw_exec = [h5_to_pkt(e[f"timestep_{nv + ex}"], nv + ex) for ex in range(1, 75)]

        for mode in modes:
            try:
                vid = [apply_stress(p, mode, rng) for p in raw_vid]
                rst = apply_stress(raw_reset, mode, rng)
                res = vt.analyze_video(vid, rst, goal, log=None)
                tr = res["tracker"]
                fast = res["fast_detector"]
                for ex, pkt in enumerate(raw_exec, start=1):
                    spkt = apply_stress(pkt, mode, rng)
                    dets = fast.detect(vt._to_frame(spkt, "front", ex), vt._to_frame(spkt, "wrist", ex))
                    tr.step(dets, src_idx=nv + ex)

                # Check if all expert picks match a tracked container of right colour within 0.03 m
                matched_ok = 0
                for _, sg, exy in expert_picks:
                    best_tid, best_d = min(((tid, float(np.linalg.norm(t["xy"] - exy)))
                                            for tid, t in tr.tracks.items()), key=lambda x: x[1])
                    col_needed = next((c for c in ("red", "green", "blue") if c in sg), "")
                    cube = tr.tracks[best_tid]["cube"]
                    if best_d < 0.03 and cube is not None and vt.colour_matches(col_needed, cube)[0]:
                        matched_ok += 1
                ok_all = (matched_ok == len(expert_picks))
                results.append((ep_name, mode, ok_all, matched_ok, len(expert_picks), res["uncertain"], res["reasons"]))
                print(f"{ep_name} {mode:12s}: match={matched_ok}/{len(expert_picks)} ok={ok_all} uncertain={res['uncertain']} reasons={res['reasons']}", flush=True)
            except Exception as exc:
                exceptions += 1
                print(f"{ep_name} {mode:12s}: EXCEPTION {exc!r}", flush=True)

    print(f"SUMMARY: {sum(r[2] for r in results)}/{len(results)} exact, exceptions={exceptions}")


if __name__ == "__main__":
    main()
