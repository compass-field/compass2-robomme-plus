#!/usr/bin/env python3
"""Summary of stress_demo.py runs: per variant, escaped / caught exceptions, fallbacks, and the resolved targets
against the demonstration's oracle grasps (as a set: "all X" steps have no order). Usage: stress_report.py <code dir>
<h5> <out root>..."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

CODE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE / "sim" / "robomme" / "tools" / "videounmask"))
sys.path.insert(0, str(CODE / "sim" / "robomme"))
from stress_demo import oracle_grasps  # noqa: E402

og = {e: oracle_grasps(sys.argv[2], e) for e in (0, 1, 2)}
for root in sys.argv[3:]:
    rows = [json.loads(l) for l in open(Path(root) / "stress.jsonl")]
    by = defaultdict(list)
    for r in rows:
        rec = {}
        try:
            rec = json.loads((Path(root) / f"d{r['demo']}_{r['variant']}" / "record.json").read_text())
        except Exception:
            pass
        txy = rec.get("target_xy")
        ok = None
        if txy is not None and not r["variant"].startswith("goal"):
            g = og[r["demo"]]
            if len(txy) == len(g):
                C = np.array([[np.linalg.norm(np.asarray(a) - b) for b in g] for a in txy])
                i, j = linear_sum_assignment(C)
                ok = bool((C[i, j] < 0.035).all())
            else:
                ok = False
        by[r["variant"]].append((r, ok, rec.get("steps")))
    print(f"== {root}: {len(rows)} runs; escaped {sum(r['escaped'] for r in rows)}, caught {sum(r['caught'] for r in rows)}")
    for v, lst in by.items():
        fb = Counter(f for r, _, _ in lst for f in r["fallbacks"])
        print(f"  {v:14s} n {len(lst)} escaped {sum(r['escaped'] for r, _, _ in lst)} caught {sum(r['caught'] for r, _, _ in lst)} "
              f"targets ok {[ok for _, ok, _ in lst]} fallbacks {dict(fb)} errors {[str(r['error'])[:50] for r, _, _ in lst if r['error']]}")
