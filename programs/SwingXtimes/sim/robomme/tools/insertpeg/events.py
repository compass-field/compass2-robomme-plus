#!/usr/bin/env python3
"""Print the event log of every InsertPeg episode in one or more run directories.

Usage: events.py <run dir> [<run dir> ...]

For each run record (ep<i>_<arm>.json) prints the status, the step count and the stage ledger (without the
box axis), then every event with its control step. Re-localisation events are omitted because they repeat
at every query.
"""
import json
import sys
from pathlib import Path

for run in sys.argv[1:]:
    for f in sorted(Path(run).glob("ep*_*.json"), key=lambda p: int(p.name[2:].split("_")[0])):
        r = json.loads(f.read_text())
        print(f"== {Path(run).name} {f.name} {r['status']} {r['steps']} ledger={ {k: v for k, v in (r.get('ledger') or {}).items() if k != 'box_axis'} }")
        for e in r["events"]:
            if "re-localisation" not in e["event"]:
                print("   ", e["step"], e["event"][:170])
