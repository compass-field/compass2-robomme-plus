#!/usr/bin/env python3
"""Summarise the button-press timing of StopCube runs from their run records (runs.jsonl).

Usage: press_summary.py <run dir> [<run dir> ...] [--episodes <first>-<last>[,...]]

Per run directory and arm: success count, statuses and steps. For field runs also, per episode: the fitted
move interval, the planned press step T_k, the detected press step and its offset from T_k in control steps,
and who pressed (policy or field), plus the counts of the chunk test.
"""
import argparse
import collections
import json
import os


def parse_eps(text):
    """Parse an episode list such as "0-9,12,20-24" into episode indices."""
    eps = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        eps.extend(range(int(a), int(b or a) + 1))
    return set(eps)


ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--episodes")
args = ap.parse_args()
keep = parse_eps(args.episodes) if args.episodes else None
for d in args.dirs:
    seen = {}
    for line in open(os.path.join(d, "runs.jsonl")):
        r = json.loads(line)
        if keep is None or r["episode"] in keep:
            seen.setdefault((r["episode"], r["mode"]), r)
    for mode in ("policy", "language", "waypoint", "field"):
        rs = [r for (e, m), r in sorted(seen.items()) if m == mode]
        if not rs:
            continue
        ok = sum(r["status"] == "success" for r in rs)
        steps = [r.get("steps") or 0 for r in rs]
        print(f"{os.path.basename(d)} {mode}: {ok}/{len(rs)} {dict(collections.Counter(r['status'] for r in rs))} "
              f"steps mean {sum(steps) / len(steps):.0f} max {max(steps)}")
        if mode != "field":
            continue
        who = collections.Counter((r.get("ledger") or {}).get("pressed_by") for r in rs)
        c = collections.Counter()
        for r in rs:
            c.update(r.get("counts") or {})
        print(f"   presses by {dict(who)}; chunks {dict(c)}")
        for r in rs:
            if r["status"] == "error":
                print(f"   ep{r['episode']:<2} error {r.get('error', '')[:80]}")
                continue
            L = r.get("ledger") or {}
            sch = L.get("schedule") or {}
            dt = (L["pressed_at"] - L["t_press_planned"]) \
                if L.get("pressed_at") is not None and L.get("t_press_planned") is not None else None
            if dt is not None:
                print(f"   ep{r['episode']:<2} {r['status']:<7} steps {r['steps']:<4} mi {sch.get('mi')} rms {sch.get('rms')} "
                      f"k {L.get('visit')} planned {L.get('t_press_planned')} pressed {L.get('pressed_at')} ({dt:+d}) "
                      f"by {L.get('pressed_by')}")
            else:
                print(f"   ep{r['episode']:<2} {r['status']:<7} steps {r['steps']:<4} mi {sch.get('mi')} no press; "
                      f"stage {L.get('stage')}")
