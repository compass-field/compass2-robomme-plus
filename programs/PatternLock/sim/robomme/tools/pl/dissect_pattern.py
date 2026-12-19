#!/usr/bin/env python3
"""Dissect PatternLock trajectories, grid geometry, dot colors, and kinematics across all 25 demos."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from tasks.plus_geo import backproject, detect, Frame

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_pl/demos/record_dataset_PatternLock.h5")


def infer_grid(objs):
    """Infer regular 0.10m grid centers from detected dot objects."""
    # Filter plausible dots: height ~0.01-0.025m, area < 0.004 m^2
    dots = [o for o in objs if 0.008 <= o.top <= 0.03 and o.area < 0.004]
    if not dots:
        return None
    pts = np.array([o.xy for o in dots])
    return pts


def extract_visited_nodes(tcp_xy, grid_nodes, hit_radius=0.025):
    """Extract ordered sequence of grid node indices visited by tcp_xy."""
    seq = []
    for p in tcp_xy:
        d = np.linalg.norm(grid_nodes - p, axis=1)
        idx = int(np.argmin(d))
        if d[idx] < hit_radius:
            if not seq or seq[-1] != idx:
                seq.append(idx)
    return seq


def main():
    with h5py.File(H5_PATH, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        for ek in ep_keys:
            ep = f[ek]
            is_demo = ep["is_demo"][:].astype(bool)
            d_tcp = ep["tcp"][is_demo]
            e_tcp = ep["tcp"][~is_demo]
            d_xy = d_tcp[:, :2]
            e_xy = e_tcp[:, :2]

            # Step sizes in exec
            steps = np.linalg.norm(np.diff(e_tcp[:, :3], axis=0), axis=1)
            # Detect direction changes / corners / pauses in d_xy
            # Build grid based on difficulty
            diff = ep.attrs["difficulty"]
            if diff == "easy":
                xs = np.array([-0.20, -0.10, 0.00])
                ys = np.array([-0.10, 0.00, 0.10])
            elif diff == "medium":
                xs = np.array([-0.25, -0.15, -0.05, 0.05])
                ys = np.array([-0.15, -0.05, 0.05, 0.15])
            else:
                xs = np.array([-0.30, -0.20, -0.10, 0.00, 0.10])
                ys = np.array([-0.20, -0.10, 0.00, 0.10, 0.20])
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            grid = np.stack([gx.ravel(), gy.ravel()], axis=1)

            seq_d = extract_visited_nodes(d_xy, grid)
            seq_e = extract_visited_nodes(e_xy, grid)

            # Check max deviation of d_xy from polyline through grid[seq_d]
            # Also check segment types (dx, dy in grid units)
            moves = []
            for a, b in zip(seq_d[:-1], seq_d[1:]):
                delta = np.round((grid[b] - grid[a]) / 0.10).astype(int)
                moves.append((int(delta[0]), int(delta[1])))

            # Check if start_p is at seq_d[0]
            d_start_err = np.linalg.norm(e_xy[0] - grid[seq_d[0]])
            d_end_err = np.linalg.norm(e_xy[-1] - grid[seq_d[-1]])

            # Check red pixels near first and last dot at start vs end of exec
            rgb_start = ep["front_rgb"][np.nonzero(~is_demo)[0][0]]
            rgb_end = ep["front_rgb"][-1]
            # Count strongly red pixels (R > 150, G < 80, B < 80)
            red_s = int(((rgb_start[..., 0] > 150) & (rgb_start[..., 1] < 80) & (rgb_start[..., 2] < 80)).sum())
            red_e = int(((rgb_end[..., 0] > 150) & (rgb_end[..., 1] < 80) & (rgb_end[..., 2] < 80)).sum())
            # Count green pixels (G > 150, R < 80, B < 80)
            grn_s = int(((rgb_start[..., 1] > 150) & (rgb_start[..., 0] < 80) & (rgb_start[..., 2] < 80)).sum())
            grn_e = int(((rgb_end[..., 1] > 150) & (rgb_end[..., 0] < 80) & (rgb_end[..., 2] < 80)).sum())

            print(
                f"{ek:11s} ({diff:6s}): n_nodes={len(seq_d)} match={seq_d==seq_e} | "
                f"moves={moves} | step_mm=[{steps.min()*1000:.1f},{np.median(steps)*1000:.1f},{steps.max()*1000:.1f}] | "
                f"start_err={d_start_err*1000:.1f}mm end_err={d_end_err*1000:.1f}mm | "
                f"red={red_s}->{red_e} grn={grn_s}->{grn_e}"
            )


if __name__ == "__main__":
    main()
