#!/usr/bin/env python3
"""Print a results table for one or more run directories.

Usage:
  summary.py <run dir> [<run dir> ...] [--resets <resets>/<Task>]

Per directory and mode: success count, statuses, success per difficulty, mean and maximum steps, chunk
counts, which actor performed each physical action (from the stage ledger), and the stage at which each
failed episode ended. The first regular record of an episode counts. With --resets, it also reports the
compile tokens and seconds per episode.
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
for d in args.dirs:
    seen = {}
    for line in open(os.path.join(d, "runs.jsonl")):
        r = json.loads(line)
        key = (r["episode"], r["mode"])     # first regular record per episode; an error record only if nothing else
        if key not in seen or seen[key].get("status") == "error":
            seen[key] = r
    for mode in ("policy", "language", "waypoint", "field"):
        x = [r for (e, m), r in sorted(seen.items()) if m == mode]
        if not x:
            continue
        ok = [r for r in x if r["status"] == "success"]
        diff = {k: f"{sum(r['status'] == 'success' for r in x if r.get('difficulty') == k)}/{sum(r.get('difficulty') == k for r in x)}"
                for k in ("easy", "medium", "hard")}
        steps = [r.get("steps") or 0 for r in x]
        print(f"{os.path.basename(d)} {mode}: {len(ok)}/{len(x)} {dict(collections.Counter(r['status'] for r in x))} "
              f"by difficulty {diff} steps mean {sum(steps) / len(steps):.0f} max {max(steps)} "
              f"(successes mean {sum(r['steps'] for r in ok) / max(len(ok), 1):.0f})")
        if mode != "policy":
            c = collections.Counter()
            for r in x:
                c.update(r.get("counts") or {})
            print(f"   chunks {dict(c)}")
            # Actor of each physical action, from every ledger list named grasps or *_by (presses_by, ...).
            actors = collections.defaultdict(collections.Counter)
            for r in x:
                for key, val in (r.get("ledger") or {}).items():
                    if isinstance(val, list) and (key == "grasps" or key.endswith("_by")):
                        for item in val:
                            if isinstance(item, dict):
                                item = item.get("by") or item.get("who") or item.get("closed_by") or "unknown"
                            actors[key][str(item)] += 1
            for key, cnt in actors.items():
                print(f"   {key}: {dict(cnt)}")
            for r in x:
                if r["status"] != "success":
                    print(f"   {r['status']} ep{r['episode']} {r.get('difficulty')} steps {r.get('steps')} "
                          f"stage {(r.get('ledger') or {}).get('stage')} {r.get('error', '')[:100]}")
if args.resets:
    u = [json.load(open(f)) for f in glob.glob(os.path.join(args.resets, "ep*/compile_usage.json"))]
    if u:
        print(f"compile: {len(u)} episodes, input tokens mean {sum(v.get('input_tokens', 0) for v in u) / len(u):.0f}, "
              f"output {sum(v.get('output_tokens', 0) for v in u) / len(u):.0f}, "
              f"seconds mean {sum(v['wall_s'] for v in u) / len(u):.1f} max {max(v['wall_s'] for v in u):.1f}")
