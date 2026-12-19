#!/usr/bin/env python3
"""Inspect H5 schema and dissect all 25 training demonstrations of PickHighlight."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_ph/demos/record_dataset_PickHighlight.h5")


def analyze_all():
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys(), key=lambda k: int(k.split("_")[-1]))
        print(f"Total episodes: {len(eps)}")
        goals = {}
        diffs = {}
        front_Ks = []
        front_exts = []

        for ep_name in eps:
            g = f[ep_name]
            goal = str(g.attrs["goal"])
            diff = str(g.attrs.get("difficulty", "?"))
            goals[goal] = goals.get(goal, 0) + 1
            diffs[diff] = diffs.get(diff, 0) + 1

            is_demo = np.asarray(g["is_demo"][()], dtype=bool)
            n_demo = int(is_demo.sum())
            n_total = len(is_demo)
            n_exec = n_total - n_demo

            front_Ks.append(np.asarray(g["front_K"][()], dtype=float))
            front_exts.append(np.asarray(g["front_extrinsic"][0], dtype=float))

            tcp = np.asarray(g["tcp"][()], dtype=float)
            fingers = np.asarray(g["fingers"][()], dtype=float)[:, 0]
            ja = np.asarray(g["joint_action"][()], dtype=float)
            rgb = np.asarray(g["front_rgb"][()])
            depth = np.asarray(g["front_depth"][()])
            ext = np.asarray(g["front_extrinsic"][0], dtype=float)
            K = np.asarray(g["front_K"][()], dtype=float)
            joints = np.asarray(g["joints"][()], dtype=float)

            # Check bright white pixels on the table across all frames!
            # Fit table from frame 0
            fr0 = plus_geo.Frame(rgb=rgb[0], depth=depth[0], extrinsic=ext, K=K, q=joints[0], eef=tcp[0], finger=float(fingers[0]))
            sc0 = plus_geo.detect(fr0)
            world0 = plus_geo.backproject(depth[0], ext, K)
            a, b, c = sc0.plane
            h0 = world0[..., 2] - (a * world0[..., 0] + b * world0[..., 1] + c)
            # Table pixels (excluding robot)
            in_ws = (np.all(np.isfinite(world0), axis=-1)
                     & (world0[..., 0] > -0.44) & (world0[..., 0] < 0.40)
                     & (world0[..., 1] > -0.45) & (world0[..., 1] < 0.45))

            # Track white pixels (R>220, G>220, B>220) near table (|h| < 0.015) over time
            white_counts = []
            for t in range(0, n_total, 1):
                r = rgb[t]
                wmask = (r[..., 0] > 215) & (r[..., 1] > 215) & (r[..., 2] > 215) & in_ws & (np.abs(h0) < 0.015)
                # Exclude robot mask only approximately by using h0<0.015 (robot is higher except fingers)
                white_counts.append(int(wmask.sum()))
            white_counts = np.array(white_counts)
            hi_frames = np.nonzero(white_counts > 30)[0]
            hi_span = (int(hi_frames[0]), int(hi_frames[-1]), int(white_counts.max())) if len(hi_frames) else None

            # Find gripper close/open events in exec steps
            e0 = n_demo
            ef = fingers[e0:]
            ee = tcp[e0:]
            g_cmd = ja[e0:, 7]
            events = []
            closed = False
            for k in range(len(ef)):
                if not closed and ef[k] < 0.032:
                    closed = True
                    events.append(("CLOSE", e0 + k, np.round(ee[k, :3], 3).tolist(), round(float(ef[k]), 4)))
                elif closed and ef[k] > 0.035:
                    closed = False
                    events.append(("OPEN", e0 + k, np.round(ee[k, :3], 3).tolist(), round(float(ef[k]), 4)))

            # Find local z minima in exec steps (for button press & grasps)
            z = ee[:, 2]
            z_min_before_first_close = None
            if events:
                fc = events[0][1] - e0
                if fc > 5:
                    idx_min = int(np.argmin(z[:fc]))
                    z_min_before_first_close = (e0 + idx_min, np.round(ee[idx_min, :3], 3).tolist())

            print(f"\n{ep_name} [{diff}]: total={n_total} demo={n_demo} exec={n_exec} | white_hi={hi_span}")
            print(f"  objs@0 ({len(sc0.objects)}): " + ", ".join(
                f"{o.colour['name']}({o.kind},xy={np.round(o.xy,3).tolist()},top={o.top:.3f},area={o.area*1e4:.1f}cm2)"
                for o in sc0.objects))
            print(f"  pre-grasp minZ: {z_min_before_first_close}")
            print(f"  grip events ({len(events)}): {events}")

        print("\n=== Summary ===")
        print("Unique goals:", goals)
        print("Difficulties:", diffs)
        print("front_K[0]:\n", front_Ks[0])
        print("max K diff:", max(np.abs(k - front_Ks[0]).max() for k in front_Ks))
        print("max ext diff:", max(np.abs(e - front_exts[0]).max() for e in front_exts))


if __name__ == "__main__":
    analyze_all()
