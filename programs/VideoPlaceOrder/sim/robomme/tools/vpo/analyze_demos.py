#!/usr/bin/env python3
"""Offline dry-run & measurement tool for VideoPlaceOrder Plus demos (observations only, no train_plan.json)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry  # noqa: F401
from tasks import vpo_plus as vpo


@dataclass
class DummyCtx:
    dump: Path
    out: Path
    instruction: str
    reset: dict
    calls: list = field(default_factory=list)
    opts: dict = field(default_factory=dict)

    def log(self, msg):
        print("  [log]", msg)


def main():
    h5p = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoPlaceOrder.h5")
    with h5py.File(h5p, "r") as f:
        for epk in sorted(f.keys()):
            g = f[epk]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            n = len(ts)
            vd = np.array([bool(g[t]["info/is_video_demo"][()]) for t in ts])
            nv = int(vd.sum())
            goal = g["setup/task_goal"][()][0].decode()
            K = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
            E = np.asarray(g[ts[nv]]["obs/front_camera_extrinsic"][()], dtype=float)

            # Simulate exact 512-frame uniform downsampling of conditioning video + first execution frame!
            v_idx = np.linspace(0, nv - 1, min(nv, 512)).round().astype(int).tolist()
            all_idx = v_idx + [nv]

            rgbs = np.stack([g[ts[i]]["obs/front_rgb"][()] for i in all_idx])
            depths = np.stack([g[ts[i]]["obs/front_depth"][()].squeeze().astype(np.int16) for i in all_idx])
            eefs = np.stack([g[ts[i]]["obs/eef_state"][()].astype(float)[:6] for i in all_idx])
            grips = np.stack([g[ts[i]]["obs/gripper_state"][()].astype(float)[:2] for i in all_idx])
            joints = np.stack([g[ts[i]]["obs/joint_state"][()].astype(float)[:7] for i in all_idx])
            src_idx = np.array(v_idx + [0], dtype=int)

            # Find expert execution grasp & release from H5 observations
            ex_eefs = np.array([g[ts[i]]["obs/eef_state"][()][:3] for i in range(nv, n)])
            ex_w = np.array([g[ts[i]]["obs/gripper_state"][()].mean() for i in range(nv, n)])
            ex_rel_idx = None
            st = "open"
            ex_grasp_xy = None
            for k in range(len(ex_w)):
                if st == "open" and ex_w[k] < 0.028:
                    st = "closed"
                    if ex_grasp_xy is None:
                        ex_grasp_xy = ex_eefs[k, :2]
                elif st == "closed" and ex_w[k] > 0.033:
                    st = "open"
                    ex_rel_idx = k
                    break
            ex_rel_xy = ex_eefs[ex_rel_idx, :2] if ex_rel_idx is not None else np.zeros(2)

            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                np.savez_compressed(tdp / "demo.npz", rgb=rgbs, depth=depths, eef=eefs,
                                    gripper=grips, joints=joints, src_index=src_idx)
                ctx = DummyCtx(dump=tdp, out=tdp, instruction=goal, reset={"extrinsic": E, "intrinsics": K})
                ev = vpo.analyze_video_evidence(ctx, sheet=None, variant="no_model")
                d_cube = float(np.linalg.norm(ev["cube_xy"] - ex_grasp_xy)) if ex_grasp_xy is not None else 9.9
                d_targ = float(np.linalg.norm(ev["target_xy"] - ex_rel_xy))
                print(f"=== {epk}: cube_err={d_cube:.4f}m targ_err={d_targ:.4f}m "
                      f"routes=({ev['cube_dec'].route},{ev['target_dec'].route}) "
                      f"bijection={ev['tracker_health']['bijection_ok']} "
                      f"swaps={ev['tracker_health']['swap_events']} t={ev['t_analyze_s']}s "
                      f"PASS={d_cube < 0.03 and d_targ < 0.03} ===")


if __name__ == "__main__":
    main()
