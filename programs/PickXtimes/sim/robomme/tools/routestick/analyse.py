#!/usr/bin/env python3
"""Compare the route driven in RouteStick runs with the demonstrated route, from run records and route.json.

Usage: analyse.py <run dir> <dump dir>/RouteStick [<first>-<last>]

Reads the measured stick-tip trace of each run record (proprioception) and the decoded route of the layout
dump (route.json); no simulator state. Prints per episode: status, steps, demonstrated route and sides, the
targets the tip reached with their control steps (the evaluator's reach test, tip within 0.03 m of a fitted
target centre and z < 0.15 m), and for each reached target the sign of the mean cross product since the
previous one (the evaluator's side test), marked ok / WRONG-TARGET / WRONG-SIDE against the demonstration.
"""
import json
import sys
from pathlib import Path

import numpy as np

def main():
    """Print the per-episode comparison for the run directory and dump directory given on the command line."""
    run, dumps = Path(sys.argv[1]), Path(sys.argv[2])
    eps = None
    if len(sys.argv) > 3:
        a, _, b = sys.argv[3].partition("-")
        eps = set(range(int(a), int(b or a) + 1))
    for f in sorted(run.glob("ep*_*.json"), key=lambda p: int(p.name[2:].split("_")[0])):
        rec = json.loads(f.read_text())
        ep = rec["episode"]
        if eps is not None and ep not in eps:
            continue
        rj = json.loads((dumps / f"ep{ep}" / "route.json").read_text())
        T = np.array(rj["slots"])[0::2, :2]
        route, sides = rj["route_tip"], rj["sides"]
        tr = rec.get("trace") or {}
        P = np.array(tr.get("p", []))
        src = tr.get("src", [])
        if not len(P):
            print(f"ep{ep}: {rec.get('status')} no trace")
            continue
        cur, reached, seg = route[0], [], []
        for s, p in enumerate(P):
            seg.append(p[:2])
            d = np.linalg.norm(T - p[:2], axis=1)
            k = int(d.argmin())
            if d[k] <= 0.03 and p[2] < 0.15 and k != cur:
                A, B = T[cur], T[k]
                l = B - A
                c = [l[0] * (q[1] - A[1]) - l[1] * (q[0] - A[0]) for q in seg]
                reached.append((k, s, 1 if np.mean(c) > 0 else -1))
                cur, seg = k, []
        exp = list(zip(route[1:], sides))
        got = [(k, sd) for k, _, sd in reached]
        ok = []
        for i, (g, e) in enumerate(zip(got, exp)):
            ok.append("ok" if g == e else ("WRONG-TARGET" if g[0] != e[0] else "WRONG-SIDE"))
        nsrc = {k: src.count(k) for k in (0, 1, 2)}
        print(f"ep{ep} {rec.get('mode')} {rec.get('status')} steps {rec.get('steps')} route {route} sides {sides} | "
              f"reached {[(k, s, sd) for k, s, sd in reached][:8]} {ok[:8]} | src {nsrc} | zmin {P[:, 2].min():.3f} "
              f"zmax {P[:, 2].max():.3f}")


if __name__ == "__main__":
    main()
