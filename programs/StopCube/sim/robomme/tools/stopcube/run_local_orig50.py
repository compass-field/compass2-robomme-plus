#!/usr/bin/env python3
"""Run all 50 Original RoboMME StopCube episodes (dev 0-11, held-out 12-49) offline (0 Plus starts)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

os.environ["ROBOMME_POLICY_REPO"] = "<ROBOMME_POLICY_REPO>"
os.environ.pop("COMPASS_LLM_BROKER", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plus_run import run_plus_episode
from tools.fake_plus.fake_plus_sim import FakePlusSim


def main():
    out_root = Path("<DEV_ROOT>/sc/work/ana/orig50_v3")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for ep in range(50):
        sim = FakePlusSim("StopCube", max_steps=700, inject=None, log=lambda m: None)
        rec = run_plus_episode(sim, out_root / f"ep{ep:02d}", task="StopCube", reset_kwargs={"episode": ep}, video=False, max_steps=700)
        st = rec.get("status")
        steps = rec.get("steps")
        err = rec.get("error")
        led = rec.get("ledger") or {}
        unseen = led.get("tracker_unseen_total", 0)
        rows.append({"ep": ep, "status": st, "steps": steps, "error": err, "unseen": unseen, "n": led.get("target_n")})
        if st != "success" or ep in (0, 11, 12, 25, 49):
            print(f"[{'PASS' if st == 'success' else 'FAIL'}] ep{ep:02d} steps={steps} N={led.get('target_n')} unseen={unseen} err={err}", flush=True)
    dev = [r for r in rows if r["ep"] < 12]
    ho = [r for r in rows if r["ep"] >= 12]
    dev_ok = sum(1 for r in dev if r["status"] == "success")
    ho_ok = sum(1 for r in ho if r["status"] == "success")
    n_exc = sum(1 for r in rows if r["error"] is not None)
    steps_arr = [r["steps"] for r in rows if r["steps"] is not None]
    summary = {
        "dev_0_11": f"{dev_ok}/12", "heldout_12_49": f"{ho_ok}/38", "total": f"{dev_ok + ho_ok}/50",
        "exceptions": n_exc, "median_steps": float(np.median(steps_arr)), "p90_steps": float(np.percentile(steps_arr, 90)),
        "wall_s": round(time.time() - t0, 1), "fails": [r for r in rows if r["status"] != "success"],
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nOriginal RoboMME 50-ep summary: dev {dev_ok}/12, held-out {ho_ok}/38, total {dev_ok+ho_ok}/50, exc={n_exc}, med={summary['median_steps']:.0f}, p90={summary['p90_steps']:.0f} ({summary['wall_s']}s)")


if __name__ == "__main__":
    main()
