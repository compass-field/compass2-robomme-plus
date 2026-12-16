#!/usr/bin/env python3
"""Run the 24-episode Gate B harsh multi-factor stress suite locally (0 Plus starts, fast sequential)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

os.environ["ROBOMME_POLICY_REPO"] = "<ROBOMME_POLICY_REPO>"
os.environ.pop("COMPASS_LLM_BROKER", None)  # offline geometry+kinematics stress (VLM tested separately in Gate A & ablation)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plus_run import run_plus_episode
from tools.fake_plus.fake_plus_sim import FakePlusSim

SUITE = [
    ("ell_nm50_ep0", 0, {"motion": "ellipse_nearmiss", "nearmiss_m": 0.050, "period": 48, "tight_tol_m": 0.038}),
    ("ell_nm48_ep1", 1, {"motion": "ellipse_nearmiss", "nearmiss_m": 0.048, "period": 44, "tight_tol_m": 0.036}),
    ("ell_nm52_ep4", 4, {"motion": "ellipse_nearmiss", "nearmiss_m": 0.052, "period": 54, "tight_tol_m": 0.038}),
    ("ell_nm50_ep7", 7, {"motion": "ellipse_nearmiss", "nearmiss_m": 0.050, "period": 46, "tight_tol_m": 0.036}),
    ("circ_p17_ep0", 0, {"motion": "fast_circle", "period": 17, "radius_m": 0.060, "tight_tol_m": 0.038}),
    ("circ_p16_ep1", 1, {"motion": "fast_circle", "period": 16, "radius_m": 0.058, "tight_tol_m": 0.036}),
    ("circ_p15_ep5", 5, {"motion": "fast_circle", "period": 15, "radius_m": 0.060, "tight_tol_m": 0.038}),
    ("circ_p18_ep8", 8, {"motion": "fast_circle", "period": 18, "radius_m": 0.062, "tight_tol_m": 0.035}),
    ("fig8_p54_ep0", 0, {"motion": "figure8_fast", "period": 54, "tight_tol_m": 0.035}),
    ("fig8_p48_ep1", 1, {"motion": "figure8_fast", "period": 48, "tight_tol_m": 0.035}),
    ("fig8_p52_ep4", 4, {"motion": "figure8_fast", "period": 52, "tight_tol_m": 0.034}),
    ("fig8_p50_ep9", 9, {"motion": "figure8_fast", "period": 50, "tight_tol_m": 0.034}),
    ("surge_ep0", 0, {"motion": "speed_surge", "period": 48, "tight_tol_m": 0.038}),
    ("surge_ep1", 1, {"motion": "speed_surge", "period": 44, "tight_tol_m": 0.038}),
    ("surge_ep5", 5, {"motion": "speed_surge", "period": 52, "tight_tol_m": 0.036}),
    ("app_ring_ep0", 0, {"appearance": "ring_recolor"}),
    ("app_grey_ep1", 1, {"appearance": "grey"}),
    ("app_spot_ep4", 4, {"appearance": "spot"}),
    ("occ_5_ep0", 0, {"motion": "ellipse_nearmiss", "nearmiss_m": 0.052, "period": 48, "occlusion": {"start": 45, "duration": 5}, "tight_tol_m": 0.038}),
    ("occ_7_ep1", 1, {"motion": "figure8_fast", "period": 54, "occlusion": {"start": 35, "duration": 7}, "tight_tol_m": 0.036}),
    ("shift_ep0", 0, {"target_shift": {"step": 50, "dx": 0.05, "dy": 0.04}}),
    ("shift_ep1", 1, {"target_shift": {"step": 45, "dx": -0.04, "dy": 0.05}}),
    ("mf_hard_fig8_ep0", 0, {"motion": "figure8_fast", "period": 50, "appearance": "combo_hard", "occlusion": {"start": 40, "duration": 6}, "tight_tol_m": 0.035}),
    ("mf_hard_circ_ep1", 1, {"motion": "fast_circle", "period": 16, "radius_m": 0.060, "appearance": "combo_hard", "tight_tol_m": 0.036}),
]


def main():
    out_root = Path("<DEV_ROOT>/sc/work/ana/gate_b_local")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for name, ep, spec in SUITE:
        sim = FakePlusSim("StopCube", max_steps=600, inject=spec, log=lambda m: None)
        rec = run_plus_episode(sim, out_root / name, task="StopCube", reset_kwargs={"episode": ep}, video=False, max_steps=600)
        st = rec.get("status")
        steps = rec.get("steps")
        err = rec.get("error")
        led = rec.get("ledger") or {}
        prem = (led.get("premises") or {}).get("resolved_by", {})
        unseen = led.get("tracker_unseen_total", 0)
        rows.append({"name": name, "ep": ep, "status": st, "steps": steps, "error": err, "unseen": unseen, "prem": prem, "spec": spec})
        print(f"[{'PASS' if st == 'success' else 'FAIL'}] {name:18s} ep={ep} steps={steps:3d} unseen={unseen} prem={prem} err={err}", flush=True)
    n_ok = sum(1 for r in rows if r["status"] == "success")
    n_exc = sum(1 for r in rows if r["error"] is not None)
    steps_arr = [r["steps"] for r in rows if r["steps"] is not None]
    summary = {
        "passed": n_ok, "total": len(rows), "exceptions": n_exc,
        "median_steps": float(np.median(steps_arr)), "p90_steps": float(np.percentile(steps_arr, 90)),
        "wall_s": round(time.time() - t0, 1), "rows": rows,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nGate B local summary: {n_ok}/{len(rows)} PASS, exceptions={n_exc}, med={summary['median_steps']:.0f}, p90={summary['p90_steps']:.0f} ({summary['wall_s']}s)")


if __name__ == "__main__":
    main()
