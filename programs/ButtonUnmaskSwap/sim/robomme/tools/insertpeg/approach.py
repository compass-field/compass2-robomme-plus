#!/usr/bin/env python3
"""Report how low and how close the carried peg came to the box in InsertPeg runs.

Usage: approach.py <run dir> [<run dir> ...]

Reads only the run records (the measured end-effector trace and finger opening) and the layout dump's region
table. A step counts as "near the box" when the gripper is closed on the peg (finger opening 0.003-0.03 m),
the end-effector is within 0.13 m of the box centre along world y, within 0.06 m along world x, and below
0.12 m. Prints per episode: status, steps, the minimum z over the near steps, and the step with the smallest
|dy| together with its z and dx (all in metres, base frame).
"""
import json
import sys
from pathlib import Path

for run in sys.argv[1:]:
    for f in sorted(Path(run).glob("ep*_*.json"), key=lambda p: int(p.name[2:].split("_")[0])):
        r = json.loads(f.read_text())
        c = r.get("compiled") or {}
        meta = Path(run).parent / "resets" / r["task"] / f"ep{r['episode']}" / "regions.json"
        reg = {x["id"]: x for x in json.loads(meta.read_text())}
        b = reg[c["box"]]["centre"] if c else None
        if b is None:
            ev = json.loads((meta.parent / "compiled.json").read_text())
            b = reg[ev["box"]]["centre"]
        t = r["trace"]
        near = [(i, p) for i, p in enumerate(t["p"]) if t["finger"][i] > 0.003 and t["finger"][i] < 0.03
                and abs(p[1] - b[1]) < 0.13 and abs(p[0] - b[0]) < 0.06 and p[2] < 0.12]
        if not near:
            print(f.name, r["status"], r["steps"], "never near the box with the peg")
            continue
        i, p = min(near, key=lambda ip: abs(ip[1][1] - b[1]))
        print(f.name, r["status"], r["steps"], f"min z {min(q[2] for _, q in near):.3f}", f"closest |dy| {abs(p[1]-b[1]):.3f} at step {i} z {p[2]:.3f} dx {p[0]-b[0]:+.3f}")
