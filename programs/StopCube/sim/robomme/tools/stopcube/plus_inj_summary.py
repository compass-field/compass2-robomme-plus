#!/usr/bin/env python3
"""Summarise StopCube Plus injection runs (pure Python): judge, timing error, visits, steps against the limit.

Usage: plus_inj_summary.py <eps dir> [-v]
For every run directory with inject.json: success, press step minus the k-th visit time (steps; negative = before
the crossing), the cube's distance at the press, counted visits against the ground truth before the press, the
step limit, the push decision (method) and failures. Episodes whose k-th visit comes before step 55 are marked
infeasible (the Plus expert is over the button at steps 39-48 and its press takes 15-28 steps).
"""
import json
import statistics
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    verbose = "-v" in sys.argv
    rows = []
    for d in sorted(root.iterdir()):
        f = d / "inject.json"
        if not d.is_dir() or not f.exists():
            continue
        inj = json.loads(f.read_text())
        rec = json.loads((d / "record.json").read_text()) if (d / "record.json").exists() else {}
        j = inj.get("judge") or {}
        m = inj.get("motion") or {}
        K = inj.get("K")
        vis = m.get("visits") or []
        tk = vis[K - 1] if K and len(vis) >= K else None
        led = rec.get("ledger") or {}
        fl = led.get("field_failure")
        if fl:
            led = led.get("field_ledger") or led
        pushes = led.get("pushes") or []
        counted = led.get("visits") or []
        ps = j.get("press_step")
        gt_before = sum(1 for v in vis if ps is not None and v < ps - 3)
        rows.append({"run": d.name, "ok": bool(j.get("success")), "shape": m.get("shape"), "visit": m.get("visit"),
                     "K": K, "tk": tk, "press": ps, "err": None if ps is None or tk is None else round(ps - tk, 2),
                     "dist": j.get("dist"), "judged_visit": j.get("visit"), "limit": inj.get("limit"),
                     "steps": rec.get("steps"), "status": rec.get("status"), "counted": len(counted),
                     "gt_before": gt_before, "push": pushes[0] if pushes else None, "error": rec.get("error"),
                     "fallback": bool(fl), "feasible": tk is None or tk >= 55,
                     "wall": round(rec.get("t_end", 0) - rec.get("t_start", 0), 1) if rec.get("t_end") else None,
                     "compile_calls": rec.get("compile_calls")})
    ok = [r for r in rows if r["ok"]]
    feas = [r for r in rows if r["feasible"]]
    print(f"{len(ok)}/{len(rows)} success; feasible {sum(r['ok'] for r in feas)}/{len(feas)}")
    errs = [r["err"] for r in rows if r["err"] is not None and r["judged_visit"] == r["K"]]
    if errs:
        print(f"press - k-th crossing (steps): median {statistics.median(errs):+.2f} min {min(errs):+.2f} max {max(errs):+.2f}")
    dists = [r["dist"] for r in rows if r["dist"] is not None and r["ok"]]
    if dists:
        print(f"cube distance at the press (successes): median {statistics.median(dists):.3f} max {max(dists):.3f}")
    steps = sorted(r["steps"] for r in rows if r["steps"])
    if steps:
        p90 = steps[int(0.9 * (len(steps) - 1))]
        marg = sorted((r["limit"] or 0) - (r["steps"] or 0) for r in rows if r["limit"] and r["steps"])
        print(f"steps per episode: median {statistics.median(steps)} p90 {p90}; limit - steps: min {marg[0] if marg else None}")
    for r in rows:
        if verbose or not r["ok"]:
            print(("OK  " if r["ok"] else "FAIL"), r["run"], r["shape"], "visit", r["visit"], "K", r["K"], "tk", r["tk"],
                  "press", r["press"], "err", r["err"], "dist", r["dist"], "judged", r["judged_visit"], "counted",
                  r["counted"], "gt_before", r["gt_before"], "feasible", r["feasible"], "push", json.dumps(r["push"]),
                  "err" if r["error"] else "", r["error"] or "", "FALLBACK" if r["fallback"] else "")


if __name__ == "__main__":
    main()
