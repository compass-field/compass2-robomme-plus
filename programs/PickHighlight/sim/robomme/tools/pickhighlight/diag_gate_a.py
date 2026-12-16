#!/usr/bin/env python3
"""Diagnose exact cause of Gate A highlight and tracking mismatches."""
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry  # noqa: F401
from tasks import pickhighlight_plus as ph
from tools.pickhighlight.test_plus_demos import H5_PATH, load_reset_dict, extract_expert_picks

with h5py.File(H5_PATH, "r") as f:
    for ep_name in ("episode_0", "episode_1", "episode_2"):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        btn_exp, expert_picks = extract_expert_picks(g, n)
        reset = load_reset_dict(g)
        btn_xy, btn_top, plane, init_cubes, _ = ph.detect_button_and_init(reset)
        tracker = ph.CubeTrackerAndHL(reset, btn_xy, btn_top, plane, init_cubes)
        print(f"\n=== {ep_name} (n_init={len(init_cubes)}) ===")
        pick_steps = {st: xy for st, xy in expert_picks}

        for t in range(1, n):
            obs = g[f"timestep_{t}/obs"]
            rgb = np.asarray(obs["front_rgb"][()], dtype=np.uint8)
            depth = np.asarray(obs["front_depth"][()], dtype=float).squeeze()
            ext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
            q = np.asarray(obs["joint_state"][()], dtype=float)
            eef = np.asarray(obs["eef_state"][()], dtype=float)
            finger = float(np.asarray(obs["gripper_state"][()]).ravel()[0])

            # Track prev positions to spot big jumps (> 4cm in 1 step!)
            prev = {tid: tr.xy.copy() for tid, tr in tracker.tracks.items()}
            tracker.update_from_obs(t, rgb, depth, ext, q, eef, finger, watch_hl=(t <= 100))

            if t == 65:
                print("  HL scores at t=65:")
                for tid, tr in sorted(tracker.tracks.items()):
                    if tr.hl_max_comb > 0.05 or tr.hl_max_rgb > 0.05 or tr.hl_max_dep > 0.05:
                        print(f"    tid={tid:2d} xy={tr.xy.round(3).tolist()} rgb={tr.hl_max_rgb:.3f} dep={tr.hl_max_dep:.3f} comb={tr.hl_max_comb:.3f} nfr={tr.hl_active_frames} span=[{tr.hl_first_t}..{tr.hl_last_t}]")

            for tid, tr in tracker.tracks.items():
                jump = float(np.linalg.norm(tr.xy - prev[tid]))
                if jump > 0.035:
                    print(f"  JUMP t={t:4d} tid={tid:2d}: {prev[tid].round(3).tolist()} -> {tr.xy.round(3).tolist()} (d={jump:.3f}m, prev_miss={tr.miss}, n_dets={len(tracker.last_dets)}, eef={eef[:3].round(3).tolist()})")

            if t in pick_steps:
                gxy = pick_steps[t]
                # Check ALL tracks and ALL raw detections near gxy!
                dists_tr = sorted((float(np.linalg.norm(tr.xy - gxy)), tid, tr.miss) for tid, tr in tracker.tracks.items())
                dists_det = sorted((float(np.linalg.norm(d.xy - gxy)), d.xy.round(3).tolist()) for d in tracker.last_dets)
                print(f"  PICK t={t:4d} gxy={gxy.round(3).tolist()}: nearest_tr={dists_tr[:2]} nearest_det={dists_det[:2]} n_dets={len(tracker.last_dets)}")
