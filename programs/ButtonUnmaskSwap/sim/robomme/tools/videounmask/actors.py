#!/usr/bin/env python3
"""Summarise which component produced the actions of VideoUnmask field runs, from the run records only.

Usage: python3 tools/videounmask/actors.py $O/<run dir> [<run dir> ...]

Per episode: status, steps, field primitives (step and name), grasp provenance from the stage ledger, and the
source of the actions in the last 15 steps, i.e. the final lift (0 = policy chunk, 1 = field correction,
2 = field primitive). Totals per run directory close the listing.
"""
import collections
import glob
import json
import os
import sys

for d in sys.argv[1:]:
    tot = collections.Counter()
    print(os.path.basename(d))
    for f in sorted(glob.glob(os.path.join(d, "ep*_*.json")), key=lambda p: int(os.path.basename(p)[2:].split("_")[0])):
        r = json.load(open(f))
        tr = r.get("trace") or {}
        src = tr.get("src", [])[-15:]
        prims = [(x["step"], x["reason"].replace("field primitive: ", "")) for x in r.get("decisions", [])
                 if str(x.get("reason", "")).startswith("field primitive")]
        led = r.get("ledger") or {}
        last = "policy" if src and max(src) == 0 else ("field" if src and min(src) > 0 else "mixed")
        tot[f"final lift by {last}"] += 1
        tot[r.get("status")] += 1
        print(f"  ep{r['episode']:<3}{r.get('difficulty') or '':<7}{r.get('status'):<8}{r.get('steps'):>5}  "
              f"grasps {led.get('grasps')} releases {led.get('releases_by')} level {led.get('ladder_level')} "
              f"empty {led.get('empty_closures')}  final lift src {src}  primitives {prims}")
    print(f"  totals {dict(tot)}")
