#!/usr/bin/env python3
"""Offline analysis of all 25 StopCube training demonstrations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402

DEFAULT_H5 = Path("$ROBOMME_STD_DIR/tasks/t1_sc/demos/record_dataset_StopCube.h5")


def make_frame(ep, t: int, cam: str = "front") -> plus_geo.Frame:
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


def analyze_episode(name: str, ep, save_vis_dir: Path | None = None):
    T = ep["front_rgb"].shape[0]
    goal = str(ep.attrs.get("goal", ""))
    diff = str(ep.attrs.get("difficulty", ""))
    tcp = np.asarray(ep["tcp"][:], dtype=float)
    fingers = np.asarray(ep["fingers"][:], dtype=float)
    jact = np.asarray(ep["joint_action"][:], dtype=float)

    # Detect at t=0
    fr0 = make_frame(ep, 0, "front")
    sc0 = plus_geo.detect(fr0)

    # Find TCP min z (the button press!)
    z_min_idx = int(np.argmin(tcp[:, 2]))
    z_min = float(tcp[z_min_idx, 2])
    press_xy = tcp[z_min_idx, :2]

    # When does TCP start descending toward z_min?
    # Look backward from z_min_idx while z is monotonically increasing or until hovering
    z_vals = tcp[:, 2]
    hover_z = float(np.median(z_vals[max(0, z_min_idx - 60):max(1, z_min_idx - 20)])) if z_min_idx > 25 else float(z_vals[0])

    # Track moving objects by frame-to-frame depth/RGB differences or plus_geo over time
    if save_vis_dir is not None:
        save_vis_dir.mkdir(parents=True, exist_ok=True)
        for t in [0, T // 4, T // 2, max(0, z_min_idx - 15), z_min_idx, T - 1]:
            Image.fromarray(ep["front_rgb"][t]).save(save_vis_dir / f"{name}_t{t:03d}_front.png")
            Image.fromarray(ep["wrist_rgb"][t]).save(save_vis_dir / f"{name}_t{t:03d}_wrist.png")

    return {
        "name": name,
        "difficulty": diff,
        "goal": goal,
        "T": int(T),
        "tcp0": np.round(tcp[0, :3], 4).tolist(),
        "finger0": round(float(fingers[0, 0]), 4),
        "finger_min": round(float(fingers[:, 0].min()), 4),
        "finger_max": round(float(fingers[:, 0].max()), 4),
        "grip_cmd_range": [round(float(jact[:, 7].min()), 2), round(float(jact[:, 7].max()), 2)],
        "z_min_idx": z_min_idx,
        "z_min": round(z_min, 4),
        "hover_z": round(hover_z, 4),
        "press_xy": np.round(press_xy, 4).tolist(),
        "t0_objects": sc0.summary()["objects"],
        "t0_dropped": [{"xy": [round(o.xy[0], 3), round(o.xy[1], 3)], "top": round(o.top, 3),
                        "area": round(o.area * 1e4, 2), "kind": o.kind, "colour": o.colour.get("name")}
                       for o in sc0.dropped],
        "plane": [round(float(x), 4) for x in sc0.plane],
    }


def main():
    h5_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_H5
    vis_dir = Path("$ROBOMME_STD_DIR/tasks/t1_sc/work/vis")
    with h5py.File(h5_path, "r") as f:
        names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        results = []
        for i, name in enumerate(names):
            res = analyze_episode(name, f[name], save_vis_dir=vis_dir if i < 3 else None)
            results.append(res)
            print(f"{name:12s} diff={res['difficulty']:6s} T={res['T']:3d} zmin@{res['z_min_idx']:3d} "
                  f"z={res['z_min']:.3f} press_xy={res['press_xy']} "
                  f"n_obj={len(res['t0_objects'])} grip={res['grip_cmd_range']}")
            for o in res["t0_objects"]:
                print(f"    obj {o['id']}: xy={o['xy']} top={o['top']:.3f} area={o['area']:.1f}cm2 "
                      f"shape={o['shape']} kind={o['kind']} col={o['colour']}")
            if res["t0_dropped"]:
                print(f"    dropped: {res['t0_dropped']}")

    out_json = Path("$ROBOMME_STD_DIR/tasks/t1_sc/work/h5_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved summary to {out_json}")


if __name__ == "__main__":
    main()
