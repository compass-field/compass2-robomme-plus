#!/usr/bin/env python3
"""Offline accuracy of the StopCube Plus visit predictors (path memory and local fit) on recorded cube tracks.

Sources: the Plus demonstrations (H5; the cube is tracked with the field's tracker) and/or premise traces of
harness runs (premise_trace.jsonl: per-step cube xy and the target in record.json). For every visit j >= 2 and
every lead L (steps before the visit), the predictions made with the data up to t_j - L are compared with the
measured visit time t_j (the counter's sub-step crossing time).

Usage: plus_pred_eval.py [--h5 FILE] [--runs DIR ...] [--leads 2,3,4,5,6,8,10]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from tasks.stopcube_plus import CubeTracker, StopCubePlusField  # noqa: E402


def tracks_from_h5(h5):
    import h5py
    from perception import detect_regions
    import plus_check
    fh = h5py.File(h5, "r")
    out = []
    for name in sorted(k for k in fh.keys() if k.startswith("episode_")):
        e = fh[name]
        goal = e["setup/task_goal"][0].decode()
        g0 = e["timestep_0"]
        regs = [r.to_json() for r in detect_regions(g0["obs/front_rgb"][()], g0["obs/front_depth"][()][..., 0],
                                                    g0["obs/front_camera_extrinsic"][()])]
        f = StopCubePlusField(plus_check.mechanical_compile(regs, goal), regs, goal)
        n = len([k for k in e.keys() if k.startswith("timestep_")])
        for t in range(n):
            g = e[f"timestep_{t}"]
            o = SimpleNamespace(step=t, p=np.asarray(g["obs/eef_state_raw/pose"][()], dtype=float),
                                depth=g["obs/front_depth"][()][..., 0], extrinsic=g["obs/front_camera_extrinsic"][()])
            f.update(o)
            if f.name == "push":
                f._go("ready")
        out.append((name, [tuple(x) for x in f.tracker.obs], f.target))
    return out


def tracks_from_runs(dirs):
    out = []
    for d in dirs:
        d = Path(d)
        rec = json.loads((d / "record.json").read_text())
        tgt = np.asarray((rec.get("ledger") or {}).get("target") or [0, 0], dtype=float)
        obs = []
        for line in (d / "premise_trace.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("cube") is not None:
                obs.append((int(r["step"]), float(r["cube"][0]), float(r["cube"][1])))
        out.append((d.name, obs, tgt))
    return out


def replay_visits(obs, target):
    """Visits of a whole track with the field's counter."""
    from tasks.plus_passes import PassCounter
    c = PassCounter(target)
    for st, x, y in obs:
        c.add(st, (x, y))
    return c.visits


def evaluate(name, obs, target, leads):
    vis = replay_visits(obs, target)
    rows = []
    for j in range(1, len(vis)):
        tv = vis[j][0]
        for L in leads:
            now = int(np.floor(tv - L))
            sub = [o for o in obs if o[0] <= now]
            prior = [v for v in vis if v[0] < now - 0.5]
            if len(prior) != j:
                continue
            tr = CubeTracker({"button": [9, 9], "cube": None})
            tr.obs = list(sub)
            mem = tr.predict_memory(target, prior, now)
            fit = tr.fit_closest(target, now)
            rows.append({"run": name, "visit": j + 1, "lead": L, "true": tv,
                         "mem": None if mem is None else round(mem[0] - tv, 2),
                         "fit": None if fit is None else round(fit[0] - tv, 2)})
    return rows


def main():
    args = sys.argv[1:]
    leads = [2, 3, 4, 5, 6, 8, 10]
    if "--leads" in args:
        leads = [int(x) for x in args[args.index("--leads") + 1].split(",")]
    tracks = []
    if "--h5" in args:
        tracks += tracks_from_h5(args[args.index("--h5") + 1])
    if "--runs" in args:
        i = args.index("--runs") + 1
        dirs = []
        while i < len(args) and not args[i].startswith("--"):
            dirs.append(args[i])
            i += 1
        tracks += tracks_from_runs(dirs)
    rows = []
    for name, obs, tgt in tracks:
        rows += evaluate(name, obs, tgt, leads)
    for L in leads:
        for key in ("mem", "fit"):
            e = np.array([r[key] for r in rows if r["lead"] == L and r[key] is not None])
            n = sum(1 for r in rows if r["lead"] == L)
            if len(e):
                print(f"lead {L:2d} {key}: n {len(e)}/{n} bias {e.mean():+.2f} mae {np.abs(e).mean():.2f} "
                      f"p90 {np.percentile(np.abs(e), 90):.2f} max {np.abs(e).max():.2f}")
            else:
                print(f"lead {L:2d} {key}: n 0/{n}")
    if "-v" in args:
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
