#!/usr/bin/env python3
"""Count the field primitives executed in InsertPeg runs, by name and by episode.

Usage: primitives.py <run dir> [<run dir> ...]

A field primitive is a decision of the run record whose reason starts with "field primitive". Prints one line
per run directory with the totals and the per-episode counts.
"""
import collections
import json
import sys
from pathlib import Path

for run in sys.argv[1:]:
    tot = collections.Counter()
    per = {}
    for f in Path(run).glob("ep*_*.json"):
        r = json.loads(f.read_text())
        c = collections.Counter(d["reason"].replace("field primitive: ", "") for d in r["decisions"]
                                if str(d.get("reason", "")).startswith("field primitive"))
        tot.update(c)
        if c:
            per[r["episode"]] = dict(c)
    print(Path(run).name, dict(tot), "episodes:", dict(sorted(per.items())))
