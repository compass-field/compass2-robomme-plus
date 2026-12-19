#!/usr/bin/env python3
"""Offline analysis of all 25 training demos for VideoPlaceButton (vpb)."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vpb/demos/record_dataset_VideoPlaceButton.h5")


def analyze_episode(name: str, ep: h5py.Group):
    goal = ep.attrs.get("goal", "")
    diff = ep.attrs.get("difficulty", "")
    is_demo = np.asarray(ep["is_demo"][:], dtype=bool)
    n_total = len(is_demo)
    n_demo = int(is_demo.sum())
    n_exec = n_total - n_demo
    exec_start = int(np.nonzero(~is_demo)[0][0]) if (~is_demo).any() else n_total

    tcp = np.asarray(ep["tcp"][:], dtype=float)
    fingers = np.asarray(ep["fingers"][:], dtype=float)
    f0 = fingers[:, 0]
    joints = np.asarray(ep["joints"][:], dtype=float)
    K = np.asarray(ep["front_K"][:], dtype=float)

    # Analyze execution trajectory: grasp (finger drop), lift (max z while closed), release (finger rise)
    exec_tcp = tcp[exec_start:]
    exec_f = f0[exec_start:]
    exec_ja = np.asarray(ep["joint_action"][exec_start:], dtype=float)
    cmd_g = exec_ja[:, 7]

    # Find grasp / release transitions in execution
    closed_idx = np.nonzero(exec_f < 0.032)[0]
    grasp_i = int(closed_idx[0]) if len(closed_idx) else -1
    # Release: first time finger rises above 0.035 after grasp_i
    rel_i = -1
    if grasp_i >= 0:
        after = np.nonzero(exec_f[grasp_i:] > 0.035)[0]
        if len(after):
            rel_i = grasp_i + int(after[0])

    grasp_p = exec_tcp[grasp_i, :3] if grasp_i >= 0 else np.full(3, np.nan)
    rel_p = exec_tcp[rel_i, :3] if rel_i >= 0 else np.full(3, np.nan)
    lift_z = float(exec_tcp[grasp_i:rel_i, 2].max()) if (grasp_i >= 0 and rel_i > grasp_i) else np.nan
    exec_end_p = exec_tcp[-1, :3] if len(exec_tcp) else np.full(3, np.nan)
    min_f_closed = float(exec_f[grasp_i:rel_i].min()) if (grasp_i >= 0 and rel_i > grasp_i) else np.nan

    # Analyze demo trajectory: find all local minima in z (dips) during demo
    demo_tcp = tcp[:n_demo]
    demo_f = f0[:n_demo]
    dips = []
    if n_demo > 5:
        z = demo_tcp[:, 2]
        # Find contiguous intervals where z < 0.10
        low = z < 0.10
        in_low = False
        s0 = 0
        for i, v in enumerate(low):
            if v and not in_low:
                in_low = True
                s0 = i
            elif not v and in_low:
                in_low = False
                seg = z[s0:i]
                bi = s0 + int(np.argmin(seg))
                dips.append((bi, demo_tcp[bi, :3].copy(), float(demo_f[bi]), s0, i))
        if in_low:
            seg = z[s0:n_demo]
            bi = s0 + int(np.argmin(seg))
            dips.append((bi, demo_tcp[bi, :3].copy(), float(demo_f[bi]), s0, n_demo))

    # Run plus_geo on reset frame (exec_start)
    fr0 = plus_geo.Frame(
        rgb=np.asarray(ep["front_rgb"][exec_start]),
        depth=np.asarray(ep["front_depth"][exec_start]),
        extrinsic=np.asarray(ep["front_extrinsic"][exec_start], dtype=float),
        K=K,
        q=joints[exec_start],
        eef=tcp[exec_start],
        finger=float(f0[exec_start]),
        cam="front",
        step=0,
    )
    sc0 = plus_geo.detect(fr0)

    print(f"=== {name} (diff={diff}, total={n_total}, demo={n_demo}, exec={n_exec}) ===")
    print(f"  goal: {goal}")
    print(f"  reset TCP: {np.round(exec_tcp[0, :3], 4)} finger={exec_f[0]:.4f}")
    print(f"  exec grasp@{grasp_i}: p={np.round(grasp_p, 4)} min_f={min_f_closed:.4f} lift_z={lift_z:.4f}")
    print(f"  exec rel@{rel_i}:   p={np.round(rel_p, 4)} end_p={np.round(exec_end_p, 4)}")
    print(f"  demo dips (z<0.10): {len(dips)}")
    for k, (bi, bp, bf, s0, s1) in enumerate(dips):
        print(f"    dip {k}: t={bi:3d} [{s0:3d}..{s1:3d}] p=({bp[0]:+.4f}, {bp[1]:+.4f}, {bp[2]:.4f}) f={bf:.4f}")
    print(f"  plus_geo reset: plane={np.round(sc0.plane, 4)} inl={sc0.plane_inliers:.2f} warn={sc0.warnings}")
    for o in sc0.objects:
        print(f"    obj {o.id}: xy=({o.xy[0]:+.4f},{o.xy[1]:+.4f}) top={o.top:.4f} area={o.area*1e4:.2f}cm2 "
              f"L={o.length:.3f} W={o.width:.3f} shape={o.shape} kind={o.kind} col={o.colour['name']} "
              f"rgb={o.colour['rgb']} split={o.split!r}")
    if sc0.dropped:
        for o in sc0.dropped:
            print(f"    DROP: xy=({o.xy[0]:+.4f},{o.xy[1]:+.4f}) top={o.top:.4f} area={o.area*1e4:.2f}cm2 "
                  f"kind={o.kind} col={o.colour['name']}")

    return {
        "name": name,
        "goal": goal,
        "diff": diff,
        "n_demo": n_demo,
        "n_exec": n_exec,
        "grasp_p": grasp_p,
        "rel_p": rel_p,
        "lift_z": lift_z,
        "min_f_closed": min_f_closed,
        "dips": dips,
        "n_objs": len(sc0.objects),
    }


def main():
    with h5py.File(H5_PATH, "r") as f:
        keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Loaded {H5_PATH.name}: {len(keys)} episodes\n")
        goals = set()
        results = []
        for k in keys:
            r = analyze_episode(k, f[k])
            goals.add(r["goal"])
            results.append(r)

        print("\n=== SUMMARY ===")
        print(f"Unique goals ({len(goals)}):")
        for g in sorted(goals):
            cnt = sum(1 for r in results if r["goal"] == g)
            print(f"  [{cnt:2d}] {g}")
        grasp_zs = [r["grasp_p"][2] for r in results if np.isfinite(r["grasp_p"][2])]
        rel_zs = [r["rel_p"][2] for r in results if np.isfinite(r["rel_p"][2])]
        lift_zs = [r["lift_z"] for r in results if np.isfinite(r["lift_z"])]
        min_fs = [r["min_f_closed"] for r in results if np.isfinite(r["min_f_closed"])]
        print(f"grasp_z: min={min(grasp_zs):.4f} med={np.median(grasp_zs):.4f} max={max(grasp_zs):.4f}")
        print(f"rel_z:   min={min(rel_zs):.4f} med={np.median(rel_zs):.4f} max={max(rel_zs):.4f}")
        print(f"lift_z:  min={min(lift_zs):.4f} med={np.median(lift_zs):.4f} max={max(lift_zs):.4f}")
        print(f"min_f:   min={min(min_fs):.4f} med={np.median(min_fs):.4f} max={max(min_fs):.4f}")


if __name__ == "__main__":
    main()
