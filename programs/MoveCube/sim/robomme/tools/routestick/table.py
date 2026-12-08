#!/usr/bin/env python3
"""Tabulate RouteStick runs: success, steps, and which component drove the motion.

Usage: table.py <run dir> [<run dir> ...] [--resets <dump dir>/RouteStick]

Per run directory: success count, failure statuses, steps, the share of executed steps and of the tip path
produced by policy chunks, field corrections and field primitives, who made the reaches, the counts of the
chunk test (including contact refusals), and (with --resets) the compile usage per episode, first and second
call together. The first record per episode counts; records with status "error" are listed separately.
"""
import argparse
import collections
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--resets", help="<dump dir>/RouteStick, for the compile usage")
args = ap.parse_args()
for d in args.dirs:
    seen, errors = {}, []
    for line in open(os.path.join(d, "runs.jsonl")):
        r = json.loads(line)
        if r.get("status") == "error":
            errors.append(r["episode"])
            continue
        seen.setdefault(r["episode"], r)
    x = [seen[k] for k in sorted(seen)]
    if not x:
        continue
    ok = [r["episode"] for r in x if r["status"] == "success"]
    fails = {r["episode"]: r["status"] for r in x if r["status"] != "success"}
    steps = [r["steps"] for r in x]
    src = collections.Counter()
    path = collections.Counter()
    reach = collections.Counter()
    counts = collections.Counter()
    for r in x:
        counts.update(r.get("counts") or {})
        led = r.get("ledger") or {}
        reach.update(led.get("reach_by", {}))
        path.update(led.get("path_m", {}))
        ep = json.load(open(os.path.join(d, f"ep{r['episode']}_{r['mode']}.json")))
        s = (ep.get("trace") or {}).get("src", [])[1:]
        src.update({"policy": s.count(0), "correction": s.count(1), "primitive": s.count(2)})
    tot = sum(src.values()) or 1
    ptot = sum(path.values()) or 1
    usage = collections.Counter()
    n_comp, n_second, n_check = 0, 0, 0
    for r in x:
        e = os.path.join(args.resets or "", f"ep{r['episode']}")
        for name in ("compile_usage.json", "compile_usage_first.json"):
            p = os.path.join(e, name)
            if args.resets and os.path.exists(p):
                u = json.load(open(p))
                usage.update({k: u.get(k, 0) for k in ("input_tokens", "output_tokens", "wall_s")})
        c = r.get("compiled") or {}
        if c:
            n_comp += 1
            n_second += bool(c.get("second_call"))
            n_check += bool(c.get("checks"))
    n = len(x)
    print(f"{os.path.basename(d)} [{x[0]['mode']}] success {len(ok)}/{n}  failures {fails}  steps mean {sum(steps) / n:.0f} "
          f"max {max(steps)}  errors(rerun) {errors}")
    if x[0]["mode"] == "field":
        print(f"   executed steps: policy {src['policy'] / tot:.0%}, correction {src['correction'] / tot:.0%}, "
              f"primitive {src['primitive'] / tot:.0%}  | tip path m: "
              + ", ".join(f"{k} {v:.2f} ({v / ptot:.0%})" for k, v in path.items()))
        print(f"   reaches by {dict(reach)}  chunks {dict(counts)}")
        print(f"   compiled by model {n_comp}/{n}, with tracker disagreement {n_check}, second calls {n_second}; "
              f"compile per episode: {usage['input_tokens'] / max(n_comp, 1):.0f} in / {usage['output_tokens'] / max(n_comp, 1):.0f} "
              f"out tokens, {usage['wall_s'] / max(n_comp, 1):.0f} s")
