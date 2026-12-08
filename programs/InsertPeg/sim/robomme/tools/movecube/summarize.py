#!/usr/bin/env python3
"""Tabulate MoveCube runs: success by compiled manner and which component performed each physical action.

Usage: summarize.py <run dir> [<run dir> ...] [--resets <dump dir>/MoveCube]

Per run directory: success, statuses, success by compiled manner, mean / max steps, and who did each physical
action (grasps by policy / at the field's grasp pose / by the field; field openings when the tracked cube was on
the target and whether they ended the episode; field sweeps; gripper overrides). It adds the per-manner and
gripper-term entries of the MoveCube ledger to what summary.py reports. Error records (no step run) are
skipped and counted.
"""
import argparse
import collections
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--resets")
args = ap.parse_args()
manner_of = {}
if args.resets:
    for f in glob.glob(os.path.join(args.resets, "ep*/compiled.json")):
        ep = int(os.path.basename(os.path.dirname(f))[2:])
        manner_of[ep] = json.load(open(f)).get("manner")
for d in args.dirs:
    seen, errors = {}, 0
    for line in open(os.path.join(d, "runs.jsonl")):
        r = json.loads(line)
        if r.get("status") == "error":
            errors += 1
            continue
        seen.setdefault(r["episode"], r)
    x = [seen[e] for e in sorted(seen)]
    if not x:
        continue
    ok = [r for r in x if r["status"] == "success"]
    steps = [r["steps"] for r in x]
    by_m = collections.defaultdict(lambda: [0, 0])
    for r in x:
        m = (r.get("compiled") or {}).get("manner") or manner_of.get(r["episode"], "?")
        by_m[m][1] += 1
        by_m[m][0] += r["status"] == "success"
    print(f"{os.path.basename(d)}: {len(ok)}/{len(x)} {dict(collections.Counter(r['status'] for r in x))} "
          f"steps mean {sum(steps) / len(steps):.0f} max {max(steps)}; by manner "
          f"{ {k: f'{a}/{b}' for k, (a, b) in sorted(by_m.items())} }; error records skipped {errors}")
    print("   failures:", [(r["episode"], r["status"], r["steps"], (r.get("ledger") or {}).get("stage")) for r in x
                           if r["status"] != "success"])
    if x[0]["mode"] != "field":
        continue
    c = collections.Counter()
    grasps = collections.Counter()
    opens = collections.Counter()
    sweeps, holds = 0, 0
    for r in x:
        c.update(r.get("counts") or {})
        L = r.get("ledger") or {}
        for g in L.get("grasps", []):
            grasps[f"{g['what']} by {g['by']}"] += 1
        for o in L.get("field_opens", []):
            ended = o.get("ended_episode", r["status"] == "success")
            opens["ended in success" if ended and r["status"] == "success" else "no success"] += 1
        sweeps += len(L.get("field_sweeps", []))
        holds += 1 if L.get("peg_hold_overrides") else 0
    pol_rel = sum(1 for r in x for rel in (r.get("ledger") or {}).get("releases", []) if rel.get("by") == "policy")
    fld_rel = sum(1 for r in x for rel in (r.get("ledger") or {}).get("releases", []) if rel.get("by") == "field")
    print(f"   chunks {dict(c)}")
    print(f"   grasps {dict(grasps)}; cube releases policy {pol_rel} field {fld_rel}; field openings on the target "
          f"{dict(opens)}; field sweeps {sweeps}; episodes where the field kept the peg held {holds}")
if args.resets:
    u = [json.load(open(f)) for f in glob.glob(os.path.join(args.resets, "ep*/compile_usage.json"))]
    if u:
        print(f"compile ({len(u)} episodes with usage): input tokens mean {sum(v.get('input_tokens', 0) for v in u) / len(u):.0f}, "
              f"output {sum(v.get('output_tokens', 0) for v in u) / len(u):.0f}, seconds mean "
              f"{sum(v['wall_s'] for v in u) / len(u):.1f} max {max(v['wall_s'] for v in u):.1f}")
