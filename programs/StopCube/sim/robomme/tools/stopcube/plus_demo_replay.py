#!/usr/bin/env python3
"""Replay the three RoboMME-Plus StopCube demonstrations (H5, allowed in Hybrid) through the StopCube Plus field's
perception and timing logic, without a simulator: binding, cube tracker, visit counter and push trigger.

For every demo frame the field's update() runs on the demo observation (front RGB-D, extrinsic, TCP). The arm in
the demo follows the expert, so only the decisions are checked: the counted visits against the visits measured
offline, and the step at which the field would push (+ its push latency) against the k-th visit.
Variants (robustness): drop (frames without a cube measurement), occl (depth blanked in boxes), noise (depth
noise), late (the field starts at a later frame; visits before it are missed by design, reported only).

Usage: plus_demo_replay.py <h5> [--variants base,drop,occl,noise] [--reps 5] [--opts JSON]
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from perception import detect_regions  # noqa: E402
from tasks.stopcube_plus import StopCubePlusField  # noqa: E402
import plus_check  # noqa: E402


def frames(e):
    n = len([k for k in e.keys() if k.startswith("timestep_")])
    for t in range(n):
        g = e[f"timestep_{t}"]
        yield t, g


def run(e, variant, rng, opts):
    goal = e["setup/task_goal"][0].decode()
    g0 = e["timestep_0"]
    rgb, dep, ext = g0["obs/front_rgb"][()], g0["obs/front_depth"][()][..., 0], g0["obs/front_camera_extrinsic"][()]
    regs = [r.to_json() for r in detect_regions(rgb, dep, ext)]
    comp = plus_check.mechanical_compile(regs, goal)
    f = StopCubePlusField(comp, regs, goal, step_limit=600, **opts)
    push = None
    boxes = []
    for t, g in frames(e):
        d = g["obs/front_depth"][()][..., 0].astype(np.float64)
        if variant == "drop" and rng.random() < 0.15:
            d = np.zeros_like(d)
        if variant == "occl":
            if rng.random() < 0.05:
                boxes.append((t + int(rng.integers(2, 8)), int(rng.integers(0, 220)), int(rng.integers(0, 220)), int(rng.integers(10, 40))))
            for (end, u, v, s) in boxes:
                if t < end:
                    d[v:v + s, u:u + s] = 0
        if variant == "noise":
            d = d + rng.normal(0, 2.0, d.shape)
        o = SimpleNamespace(step=t, p=np.asarray(g["obs/eef_state_raw/pose"][()], dtype=float), depth=d, extrinsic=ext,
                            rgb=None, wrist=None)
        o.extrinsic = g["obs/front_camera_extrinsic"][()]
        ev = f.update(o)
        if f.name == "push" and push is None:
            push = t
        if f.name == "push":
            f._go("ready")        # replay: keep looking (the demo arm never presses here)
    return f, push


def main():
    import h5py
    args = sys.argv[1:]
    h5 = args[0]
    variants = ["base"]
    reps, opts = 1, {}
    if "--variants" in args:
        variants = args[args.index("--variants") + 1].split(",")
    if "--reps" in args:
        reps = int(args[args.index("--reps") + 1])
    if "--opts" in args:
        opts = json.loads(args[args.index("--opts") + 1])
    fh = h5py.File(h5, "r")
    exc = 0
    for name in sorted(k for k in fh.keys() if k.startswith("episode_")):
        e = fh[name]
        for var in variants:
            for r in range(reps if var != "base" else 1):
                rng = np.random.default_rng(r)
                try:
                    f, push = run(e, var, rng, opts)
                    led = f.ledger()
                    print(name, var, r, "k", f.k, "visits", [v[0] for v in led["visits"]], "push_decision", push,
                          "pushes", [(p.get("step"), p.get("t_star"), p.get("t_aim"), p.get("how")) for p in led["pushes"]][:2], "misses", led["tracker"]["misses"],
                          "near", led["near_misses"][:3], "premise", led["premise"]["breaks"][:1], "checks", led["checks"])
                except Exception:
                    exc += 1
                    print(name, var, r, "EXCEPTION", traceback.format_exc()[-800:])
    print("exceptions", exc)


if __name__ == "__main__":
    main()
