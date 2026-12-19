#!/usr/bin/env python3
"""Offline analysis of all 25 MoveCube training H5 demonstrations."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

CODE_ROBOMME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROBOMME))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_mc/demos/record_dataset_MoveCube.h5")


def frame_at(ep, t, cam="front"):
    return plus_geo.Frame(
        rgb=np.asarray(ep[f"{cam}_rgb"][t]),
        depth=np.asarray(ep[f"{cam}_depth"][t]),
        extrinsic=np.asarray(ep[f"{cam}_extrinsic"][t], dtype=float),
        K=np.asarray(ep[f"{cam}_K"][()], dtype=float),
        q=np.asarray(ep["joints"][t], dtype=float),
        eef=np.asarray(ep["tcp"][t], dtype=float),
        finger=float(ep["fingers"][t, 0]),
        cam=cam,
        step=int(t),
    )


def analyze():
    with h5py.File(H5_PATH, "r") as f:
        keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Total episodes: {len(keys)}")
        goals = set()
        for k in keys:
            ep = f[k]
            goal = ep.attrs["goal"]
            diff = ep.attrs["difficulty"]
            goals.add(goal)
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            n_total = len(is_demo)
            n_demo = int(is_demo.sum())
            n_exec = n_total - n_demo
            tcp = np.asarray(ep["tcp"][()], dtype=float)
            fingers = np.asarray(ep["fingers"][()], dtype=float)[:, 0]
            jact = np.asarray(ep["joint_action"][()], dtype=float)

            # Demo phase kinematics
            demo_tcp = tcp[:n_demo]
            demo_f = fingers[:n_demo]
            demo_gcmd = jact[:n_demo, 7]

            # Exec phase kinematics
            exec_tcp = tcp[n_demo:]
            exec_f = fingers[n_demo:]
            exec_gcmd = jact[n_demo:, 7]

            # Detect gripper closing / minimum finger / max Z during movement
            demo_min_f = float(demo_f.min()) if n_demo > 0 else np.nan
            demo_max_z = float(demo_tcp[:, 2].max()) if n_demo > 0 else np.nan
            demo_min_z = float(demo_tcp[:, 2].min()) if n_demo > 0 else np.nan
            exec_min_f = float(exec_f.min()) if n_exec > 0 else np.nan
            exec_max_z = float(exec_tcp[:, 2].max()) if n_exec > 0 else np.nan
            exec_min_z = float(exec_tcp[:, 2].min()) if n_exec > 0 else np.nan

            # Detect objects at demo start (t=0), demo end (t=n_demo-1), exec start (t=n_demo), exec end (t=n_total-1)
            sc_d0 = plus_geo.detect(frame_at(ep, 0))
            sc_e0 = plus_geo.detect(frame_at(ep, n_demo))
            sc_ef = plus_geo.detect(frame_at(ep, n_total - 1))

            def fmt_objs(sc):
                return [(o.colour["name"], round(o.xy[0], 3), round(o.xy[1], 3), round(o.top, 3), round(o.area * 1e4, 1), o.kind)
                        for o in sc.objects]

            # Check if gripper closed in demo vs exec
            demo_closed_steps = int((demo_f < 0.032).sum())
            exec_closed_steps = int((exec_f < 0.032).sum())

            print(f"{k:10s} [{diff:6s}] demo={n_demo:3d} exec={n_exec:3d} | "
                  f"demo f_min={demo_min_f:.3f} (cl={demo_closed_steps:3d}) z=[{demo_min_z:.3f},{demo_max_z:.3f}] | "
                  f"exec f_min={exec_min_f:.3f} (cl={exec_closed_steps:3d}) z=[{exec_min_z:.3f},{exec_max_z:.3f}]")
            print(f"   e0 objs ({len(sc_e0.objects)}): {fmt_objs(sc_e0)}")
            print(f"   ef objs ({len(sc_ef.objects)}): {fmt_objs(sc_ef)}")
        print("\nUnique goals:")
        for g in sorted(goals):
            print(" ", repr(g))


if __name__ == "__main__":
    analyze()
