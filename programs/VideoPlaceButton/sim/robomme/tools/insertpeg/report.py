#!/usr/bin/env python3
"""Tabulate InsertPeg field runs per episode from their run records.

Usage: report.py <run dir> [<run dir> ...]

Per episode: status, steps, final stage, pick / carry / align durations in control steps (from the events),
alignment events, turns, losses, and for failures the last accepted and the last rejected action chunk of the
chunk test. Per run directory it then reports how many episodes reached alignment at the entrance (insert end
pointing in, on the hole axis, at hole height) and how many of those succeeded.
"""
import json
import sys
from pathlib import Path

for run in sys.argv[1:]:
    n_al = n_al_ok = 0
    ok = 0
    rows = sorted(Path(run).glob("ep*_*.json"), key=lambda p: int(p.name[2:].split("_")[0]))
    for f in rows:
        r = json.loads(f.read_text())
        L = r.get("ledger") or {}
        ev = r["events"]
        lift = next((e["step"] for e in ev if e["event"].startswith("lifted")), None)
        al = next((e["step"] for e in ev if e["event"].startswith("align:")), None)
        aligned = L.get("aligned_at") or []
        succ = r["status"] == "success"
        ok += succ
        if aligned:
            n_al += 1
            n_al_ok += succ
        dec = r.get("decisions") or []
        last_acc = next((d for d in reversed(dec) if d.get("accept")), None)
        last_rej = next((d for d in reversed(dec) if not d.get("accept")), None)
        fmt = lambda d: "-" if d is None else f"{d['step']}:{d.get('stage')}:{(d.get('reason') or '')[:28]}->{d.get('chunk_end') or (d.get('corr') or [[None]])[-1]}"
        print(f"{Path(run).name} ep{r['episode']:<2} {r['status']:<7} {r['steps']:>4} stage={L.get('stage')} "
              f"pick={lift} carry={None if (lift is None or al is None) else al - lift} "
              f"align={None if al is None else r['steps'] - al} aligned_at={aligned} turns={L.get('turns')} "
              f"lost={L.get('lost')} inserts_by={L.get('inserts_by')} grasps={L.get('grasps')}")
        if not succ:
            print(f"      last accepted {fmt(last_acc)} | last rejected {fmt(last_rej)}")
    print(f"== {Path(run).name}: {ok}/{len(rows)} success; aligned at the entrance in {n_al}, of which {n_al_ok} succeeded")
