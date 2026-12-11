"""Summarize an M5 suite output directory (results.txt + per-episode record.json)."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np


def main():
    out = Path(sys.argv[1])
    res_file = out / "results.txt"
    if not res_file.exists():
        print("no results.txt")
        return
    rows = []
    for line in res_file.read_text().splitlines():
        if not line.strip():
            continue
        name = line.split()[0]
        rec_p = out / name / "record.json"
        rec = json.loads(rec_p.read_text()) if rec_p.exists() else {}
        rows.append((name, rec))

    n = len(rows)
    succ = sum(1 for _, r in rows if r.get("status") == "success")
    exc = sum(1 for _, r in rows if r.get("error") or r.get("build_error"))
    steps = [int(r.get("steps", 0)) for _, r in rows if r.get("steps") is not None]
    walls = [float(r.get("t_end", 0) - r.get("t_start", 0)) for _, r in rows if r.get("t_end") and r.get("t_start")]
    mcalls = [len(r.get("model_calls") or []) for _, r in rows]
    ladders = Counter()
    prem_win = 0
    prem_reb = 0
    for name, r in rows:
        led = r.get("ledger") or {}
        for k, v in (led.get("ladder") or {}).items():
            ladders[k] += int(v)
        pr = led.get("premises") or {}
        prem_win += int(pr.get("windows", 0))
        prem_reb += int(pr.get("rebuilds", 0))
        st = r.get("status", "missing")
        stp = r.get("steps", -1)
        mc = len(r.get("model_calls") or [])
        wl = float(r.get("t_end", 0) - r.get("t_start", 0))
        lad = led.get("ladder")
        win = pr.get("windows", 0)
        err = r.get("error") or ("build_err" if r.get("build_error") else None)
        print(f"  {name:24s} {st:8s} steps={stp:4d} mcalls={mc:2d} wall={wl:5.1f}s ladder={lad} win={win} err={err}")
    med_s = float(np.median(steps)) if steps else 0.0
    p90_s = float(np.percentile(steps, 90)) if steps else 0.0
    med_w = float(np.median(walls)) if walls else 0.0
    max_mc = max(mcalls) if mcalls else 0
    print(f"TOTAL: {succ}/{n} ({100.0*succ/max(n,1):.1f}%) | exceptions={exc} | "
          f"steps med={med_s:.0f} p90={p90_s:.0f} | wall med={med_w:.1f}s | "
          f"model_calls total={sum(mcalls)} (max={max_mc}) | ladder={dict(ladders)} | "
          f"premise_win={prem_win} rebuilds={prem_reb}")


if __name__ == "__main__":
    main()
