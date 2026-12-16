#!/usr/bin/env python3
"""Offline VLM-on vs VLM-off ablation on challenging/ambiguous perturbed Plus demos (low_contrast + grey)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks.mc_perception import parse_scene
from tasks.mc_video import analyze_conditioning_video, build_candidates, verify_with_vlm
from tools.mc.test_plus_demos import H5_PATH, SKILL_DIR, load_demo_dict, perturb_rgb

out_dir = Path("<DEV_ROOT>/mc/work/ana/vlm_ablation")
out_dir.mkdir(parents=True, exist_ok=True)

rows = []
with h5py.File(H5_PATH, "r") as f:
    for mode in ("low_contrast", "warm"):
        for epk in sorted(f.keys()):
            g = f[epk]
            var = g["setup/variant"][()].decode() if isinstance(g["setup/variant"][()], bytes) else str(g["setup/variant"][()])
            Kf = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
            Kw = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
            ts = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestep_"))
            demo_ts = [i for i in ts if bool(g[f"timestep_{i}/info/is_video_demo"][()])]
            exec_ts = [i for i in ts if not bool(g[f"timestep_{i}/info/is_video_demo"][()])]
            exec_ja = np.array([g[f"timestep_{i}/action/joint_action"][()] for i in exec_ts])
            exec_eef = np.array([g[f"timestep_{i}/obs/eef_state"][()] for i in exec_ts])
            c_idx = next((r for r in range(1, len(exec_ts)) if exec_ja[r, -1] < 0 and exec_ja[r - 1, -1] > 0), 0)
            actual_xy = exec_eef[c_idx, :2]

            demo_d = load_demo_dict(g, demo_ts, pert=mode)
            o0 = g[f"timestep_{exec_ts[0]}/obs"]
            frgb = perturb_rgb(o0["front_rgb"][()], mode)
            wrgb = perturb_rgb(o0["wrist_rgb"][()], mode)
            fdep = o0["front_depth"][()][..., 0]
            wdep = o0["wrist_depth"][()][..., 0]
            fext = np.asarray(o0["front_camera_extrinsic"][()], dtype=float)
            wext = np.asarray(o0["wrist_camera_extrinsic"][()], dtype=float)

            sc = parse_scene(frgb, fdep, fext, wrgb, wdep, wext, Kf, Kw)
            cands = build_candidates(sc)
            va_off = analyze_conditioning_video(demo_d, sc, Kf, Kw)
            b_off = next((c for c in cands if c.kind == va_off.method), None)
            err_off = float(np.linalg.norm(b_off.xy - actual_xy)) if b_off is not None else 9.99
            ok_off = (va_off.method == var) and (err_off < 0.035)

            # VLM-on (high effort)
            va_on = analyze_conditioning_video(demo_d, sc, Kf, Kw)
            calls = []
            va_on = verify_with_vlm(
                out_dir / f"{mode}_{epk}", SKILL_DIR, demo_d,
                frgb, fext, wrgb, wext, sc, cands, va_on, calls,
                log=lambda m: print("   ", m), K_front=Kf, K_wrist=Kw,
                effort="high", timeout=110, max_calls=6,
            )
            b_on = next((c for c in cands if c.cid == va_on.selected_candidate_id), None) or next((c for c in cands if c.kind == va_on.method), None)
            err_on = float(np.linalg.norm(b_on.xy - actual_xy)) if b_on is not None else 9.99
            ok_on = (va_on.method == var) and (err_on < 0.035)

            print(f"[{mode:12s}] {epk} ({var:5s}): VLM-OFF={ok_off} (m={va_off.method}, err={err_off*100:.1f}cm) | VLM-ON={ok_on} (m={va_on.method}, err={err_on*100:.1f}cm, t={calls[0]['wall_s'] if calls else 0:.1f}s)")
            rows.append(dict(mode=mode, ep=epk, true=var, ok_off=ok_off, ok_on=ok_on, err_off=round(err_off,4), err_on=round(err_on,4), wall_s=calls[0]["wall_s"] if calls else 0.0))

(out_dir / "ablation.json").write_text(json.dumps(rows, indent=1))
print(f"\nABLATION SUMMARY: VLM-OFF={sum(r['ok_off'] for r in rows)}/{len(rows)}, VLM-ON={sum(r['ok_on'] for r in rows)}/{len(rows)}")
