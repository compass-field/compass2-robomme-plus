#!/usr/bin/env python3
"""Analyze trajectory structure, pillars, discs, clearances, and arc geometry across all 25 RouteStick demos."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_rs/demos/record_dataset_RouteStick.h5")


def main():
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted([k for k in f.keys() if k.startswith("episode_")], key=lambda s: int(s.split("_")[1]))

        for ep_name in eps:
            ep = f[ep_name]
            diff = str(ep.attrs.get("difficulty", ""))
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            tcp = np.asarray(ep["tcp"][()], dtype=float)
            vid_tcp = tcp[is_demo]
            exec_tcp = tcp[~is_demo]
            n = len(vid_tcp)

            # Check every 50 steps (or local speed minima)
            speeds = np.linalg.norm(np.diff(vid_tcp[:, :2], axis=0), axis=1)
            # Sample points every 50 steps
            k50 = list(range(0, n, 50)) + [n - 1]
            # Check speed at multiples of 50
            low_sp = [t for t in range(1, n - 1) if speeds[t] < 0.002]

            # Detect pillars across multiple frames of the video (since the robot moves out of the way!)
            pillar_obs = []
            disc_obs = []
            sample_ts = np.linspace(0, n - 1, min(10, n)).astype(int)
            for t in sample_ts:
                fr = plus_geo.Frame(
                    rgb=np.asarray(ep["front_rgb"][t]),
                    depth=np.asarray(ep["front_depth"][t]),
                    extrinsic=np.asarray(ep["front_extrinsic"][t], dtype=float),
                    K=np.asarray(ep["front_K"][()], dtype=float),
                    q=np.asarray(ep["joints"][t], dtype=float),
                    eef=np.asarray(ep["tcp"][t], dtype=float),
                    finger=0.0,
                    cam="front",
                    step=int(t),
                )
                sc = plus_geo.detect(fr, drop=())
                for o in sc.objects:
                    if not o.edge and 0.08 < o.top < 0.12 and o.area > 0.0012:
                        pillar_obs.append(o.xy)
                    elif not o.edge and 0.008 < o.top < 0.03 and o.area > 0.0008:
                        disc_obs.append(o.xy)

            # Cluster pillar_obs and disc_obs
            def cluster(pts, rad=0.035):
                clusters = []
                for p in pts:
                    p = np.asarray(p, dtype=float)
                    placed = False
                    for c in clusters:
                        if np.linalg.norm(p - np.mean(c, axis=0)) < rad:
                            c.append(p)
                            placed = True
                            break
                    if not placed:
                        clusters.append([p])
                return np.array([np.mean(c, axis=0) for c in clusters]) if clusters else np.zeros((0, 2))

            pillars = cluster(pillar_obs, 0.035)
            discs = cluster(disc_obs, 0.035)

            # Min distance from trajectory to any pillar
            if len(pillars):
                d_to_p = np.linalg.norm(vid_tcp[:, None, :2] - pillars[None, :, :], axis=2)
                min_clr = float(d_to_p.min())
            else:
                min_clr = -1.0

            # Distance from every 50-step point to nearest disc
            if len(discs):
                pts50 = vid_tcp[k50, :2]
                d50 = np.min(np.linalg.norm(pts50[:, None, :] - discs[None, :, :], axis=2), axis=1)
                max_d50 = float(d50.max())
            else:
                max_d50 = -1.0

            # Total path length
            path_len = float(speeds.sum())
            print(
                f"{ep_name:10s} [{diff:6s}] n={n:3d} ({n//50} segs) len={path_len:.3f}m "
                f"pillars={len(pillars)} discs={len(discs)} min_pillar_clr={min_clr*1000:4.1f}mm "
                f"max_k50_disc_err={max_d50*1000:4.1f}mm"
            )


if __name__ == "__main__":
    main()
