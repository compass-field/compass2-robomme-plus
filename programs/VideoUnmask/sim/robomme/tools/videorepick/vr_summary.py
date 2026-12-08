#!/usr/bin/env python3
"""Summarise VideoRepick runs from their run records: success, steps, and who closed and opened the gripper.

Usage: vr_summary.py <run dir> [<run dir> ...] [--resets $O/resets/VideoRepick] [--episodes <first>-<last>]

Per run directory and arm: success count, statuses, success by difficulty and steps. For field runs also: the
counts of the chunk test, who closed the gripper on a grasp and who opened it on a put-down, field primitives
by name, and the failed episodes with their stage and repeat count. With --resets the compile usage of the
layouts is added. The first non-error record per (episode, arm) counts.
"""
import argparse
import collections
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--resets")
ap.add_argument("--episodes")
args = ap.parse_args()
eps = None
if args.episodes:
    a, _, b = args.episodes.partition("-")
    eps = set(range(int(a), int(b or a) + 1))
for d in args.dirs:
    seen = {}
    for line in open(os.path.join(d, "runs.jsonl")):
        r = json.loads(line)
        if eps is not None and r["episode"] not in eps:
            continue
        # Keep the first non-error record; an error record only fills an empty slot.
        if r.get("status") == "error" and (r["episode"], r["mode"]) in seen:
            continue
        if (r["episode"], r["mode"]) in seen and seen[(r["episode"], r["mode"])].get("status") != "error":
            continue
        seen[(r["episode"], r["mode"])] = r
    for mode in ("policy", "language", "waypoint", "field"):
        x = [r for (e, m), r in sorted(seen.items()) if m == mode]
        if not x:
            continue
        ok = [r for r in x if r["status"] == "success"]
        st = collections.Counter(r["status"] for r in x)
        diff = {k: f"{sum(r['status'] == 'success' for r in x if r.get('difficulty') == k)}/{sum(r.get('difficulty') == k for r in x)}"
                for k in ("easy", "medium", "hard")}
        steps = [r.get("steps") or 0 for r in x if r["status"] != "error"]
        print(f"{os.path.basename(d)} {mode}: {len(ok)}/{len(x)} {dict(st)} by difficulty {diff} "
              f"steps mean {sum(steps) / max(len(steps), 1):.0f} max {max(steps, default=0)}")
        if mode != "field":
            continue
        c, g, p, prim = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        for r in x:
            c.update(r.get("counts") or {})
            led = r.get("ledger") or {}
            g.update(led.get("grasps", []))
            p.update(q["by"] for q in led.get("puts", []))
            f = os.path.join(d, f"ep{r['episode']}_field.json")
            if os.path.exists(f):
                for dec in json.load(open(f)).get("decisions", []):
                    if dec.get("reason", "").startswith("field primitive: "):
                        prim[dec["reason"][17:]] += 1   # strip the "field primitive: " prefix
        print(f"   chunks {dict(c)}\n   grasps closed by {dict(g)}\n   put-downs opened by {dict(p)}\n"
              f"   field primitives {dict(prim)}")
        for r in x:
            if r["status"] != "success":
                led = r.get("ledger") or {}
                print(f"   {r['status']} ep{r['episode']} {r.get('difficulty')} steps {r.get('steps')} stage {led.get('stage')} "
                      f"count {led.get('count')}/{led.get('repeat')} {r.get('error', '')[:100]}")
if args.resets:
    u, src = [], collections.Counter()
    for e in sorted(eps) if eps else range(0, 50):
        f = os.path.join(args.resets, f"ep{e}", "compile_usage.json")
        cj = os.path.join(args.resets, f"ep{e}", "compiled.json")
        if os.path.exists(cj):
            src[json.load(open(cj)).get("source", "model")] += 1
            if os.path.exists(f):
                u.append(json.load(open(f)))
        else:
            src["not compiled"] += 1
    if u:
        print(f"compile: {len(u)} model decisions {dict(src)}, input tokens mean "
              f"{sum(v.get('input_tokens', 0) for v in u) / len(u):.0f}, output {sum(v.get('output_tokens', 0) for v in u) / len(u):.0f}, "
              f"seconds mean {sum(v['wall_s'] for v in u) / len(u):.1f} max {max(v['wall_s'] for v in u):.1f}")
