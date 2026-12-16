#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay Test + M4 Offline VLM Binding Validation for ButtonUnmaskSwap."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg
from tasks.bus_tracker import ButtonUnmaskTracker, parse_instruction_colors
from tasks.bus_vlm import VLMBudget, vlm_bind_initial_cubes

H5_PATH = Path("<DEV_ROOT>/bus/demos/h5/record_dataset_ButtonUnmaskSwap.h5")


def dec(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.dtype.kind in ("S", "O", "U"):
        return dec(v.flat[0]) if v.size else ""
    return str(v)


def extract_observed_events(g, ts):
    """Extract observed button press positions and actual container grasp positions from robot trajectory."""
    eefs = np.array([g[tk]["obs"]["eef_state"][()].astype(float) for tk in ts])
    grips = np.array([float(np.mean(g[tk]["obs"]["gripper_state"][()])) for tk in ts])
    sgs = [dec(g[tk]["info"]["simple_subgoal"][()]) for tk in ts]
    spans = []
    for t, sg in enumerate(sgs):
        if not spans or spans[-1][2] != sg:
            spans.append([t, t, sg])
        else:
            spans[-1][1] = t
    btn_presses = []
    pickups = []
    for t0, t1, sg in spans:
        sl = sg.lower()
        if "press" in sl and "button" in sl:
            end = min(len(ts) - 1, t1 + 10)
            i = int(np.argmin(eefs[t0:end + 1, 2])) + t0
            btn_presses.append((i, eefs[i, :2].copy(), float(eefs[i, 2])))
        elif "pick up" in sl:
            # Find actual grasp moment: LAST low z (<0.085) with container-held finger width (0.012..0.032) before lift
            grasp_idx = [
                t for t in range(t0, t1 + 1)
                if eefs[t, 2] < 0.085 and 0.012 <= grips[t] <= 0.033
            ]
            t_grasp = grasp_idx[-1] if grasp_idx else t1
            # Check right before robot descends into mask range (z ~ 0.12..0.14 right before t_grasp)
            pre = [t for t in range(max(t0, t_grasp - 60), t_grasp) if 0.115 <= eefs[t, 2] <= 0.145]
            t_check = pre[-1] if pre else max(t0, t_grasp - 25)
            cols = parse_instruction_colors(sg)
            col = cols[0] if cols else "unknown"
            pickups.append((t_check, t_grasp, t1, col, eefs[t_grasp, :2].copy()))
    return btn_presses, pickups, eefs, grips


def run_demo(g, epk: str, test_vlm: bool = False):
    diff = dec(g["setup"]["difficulty"][()])
    goal = dec(g["setup"]["task_goal"][()])
    Kf = g["setup"]["front_camera_intrinsic"][()].astype(float)
    Kw = g["setup"]["wrist_camera_intrinsic"][()].astype(float)
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    T = len(ts)

    btn_presses, pickups, eefs, grips = extract_observed_events(g, ts)
    logs = []
    tr = ButtonUnmaskTracker(goal, front_K=Kf, wrist_K=Kw, log=lambda m: logs.append(m))

    t0_wall = time.time()
    fr0 = pg.frame_from_h5(g[ts[0]], "front", 0)
    wr0 = pg.frame_from_h5(g[ts[0]], "wrist", 0)
    tr.init_from_frame0(fr0, wr0)

    vlm_info = None
    if test_vlm:
        cache_dir = Path(f"<DEV_ROOT>/bus/work/ana/vlm_gate_a/{epk}")
        budget = VLMBudget(max_calls=2, max_seconds=220.0, timeout=110, effort="high", cache_dir=cache_dir)
        ok_v, v_cols, v_map, v_why = vlm_bind_initial_cubes(
            budget, goal, tr.cubes, fr0.rgb, wr0.rgb, log=lambda m: print("  " + m, flush=True)
        )
        # Compare VLM cube IDs vs heuristic cube IDs
        heur_map = {c.color: c.cube_id for c in tr.cubes if c.color in tr.target_colors}
        vlm_info = {
            "ok": ok_v, "v_cols": v_cols, "v_map": v_map, "heur_map": heur_map,
            "match": v_map == heur_map, "stats": budget.stats(), "why": v_why,
        }
        if ok_v:
            tr.apply_vlm_cube_binding(v_map)

    btn_errs = [min((float(np.linalg.norm(b - p_b)) for b in tr.buttons), default=9.9) for _, p_b, _ in btn_presses]

    pickup_results = {}
    held_tid = None
    for t, tk in enumerate(ts):
        obs = g[tk]["obs"]
        q = obs["joint_state"][()].astype(float)
        eef = obs["eef_state"][()].astype(float)[:3]
        finger = float(np.mean(obs["gripper_state"][()]))
        frgb = obs["front_rgb"][()]
        fdep = obs["front_depth"][()].squeeze().astype(float)
        fext = obs["front_camera_extrinsic"][()].astype(float)
        wrgb = obs["wrist_rgb"][()]
        wdep = obs["wrist_depth"][()].squeeze().astype(float)
        wext = obs["wrist_camera_extrinsic"][()].astype(float)

        if held_tid is None and 0.010 < finger < 0.032 and eef[2] > 0.085 and tr.covered:
            best = min(tr.tracks.values(), key=lambda x: float(np.linalg.norm(x.xy - eef[:2])), default=None)
            if best is not None and float(np.linalg.norm(best.xy - eef[:2])) < 0.06:
                held_tid = best.tid
        elif held_tid is not None and finger > 0.034:
            held_tid = None

        tr.update(
            step=t, front_rgb=frgb, front_depth=fdep, front_ext=fext,
            q=q, eef=eef, finger=finger,
            wrist_rgb=wrgb, wrist_depth=wdep, wrist_ext=wext,
            held_tid=held_tid,
        )

        for idx, (t_check, t_grasp, t_end, col, p_grasp) in enumerate(pickups):
            if t == t_check:
                tk_obj = tr.find_track_for_color(col)
                if tk_obj is not None:
                    err = float(np.linalg.norm(tk_obj.xy - p_grasp))
                    nearest_any = min(tr.tracks.values(), key=lambda x: float(np.linalg.norm(x.xy - p_grasp)))
                    d_any = float(np.linalg.norm(nearest_any.xy - p_grasp))
                    pickup_results[idx] = {
                        "col": col, "t_check": t_check, "t_grasp": t_grasp,
                        "pred_xy": np.round(tk_obj.xy, 3).tolist(),
                        "obs_xy": np.round(p_grasp, 3).tolist(),
                        "err_m": round(err, 4),
                        "miss": tk_obj.miss,
                        "nearest_tid_col": nearest_any.color,
                        "nearest_d": round(d_any, 4),
                        "ok": err < 0.045,
                    }
                else:
                    pickup_results[idx] = {"col": col, "ok": False, "err_m": 9.9}

    dt = time.time() - t0_wall
    ok_picks = sum(1 for r in pickup_results.values() if r["ok"])
    print("=" * 90, flush=True)
    print(f"{epk} ({diff}, T={T}) | wall={dt:.1f}s ({dt/T*1000:.1f} ms/st) | targets={tr.target_colors}", flush=True)
    print(f"  buttons={len(tr.buttons)} cap_err={[round(e*1000,1) for e in btn_errs]}mm | "
          f"cubes@t0={len(tr.cubes)} covered@{tr.cover_step} tracks={len(tr.tracks)} merges={len(tr.merges)}", flush=True)
    if vlm_info:
        print(f"  VLM bind: ok={vlm_info['ok']} match={vlm_info['match']} v_map={vlm_info['v_map']} "
              f"heur={vlm_info['heur_map']} stats={vlm_info['stats']}", flush=True)
    print(f"  pickups tracked (<4.5cm): {ok_picks}/{len(pickups)}", flush=True)
    for idx in sorted(pickup_results):
        r = pickup_results[idx]
        print(f"    pick {idx+1} ({r['col']:6s} @t={r.get('t_check')}/{r.get('t_grasp')}): "
              f"err={r['err_m']*100:.1f}cm pred={r.get('pred_xy')} obs={r.get('obs_xy')} "
              f"miss={r.get('miss')} nearest={r.get('nearest_tid_col')}({r.get('nearest_d',0)*100:.1f}cm) "
              f"{'PASS' if r['ok'] else 'FAIL'}", flush=True)
    return ok_picks, len(pickups), max(btn_errs), vlm_info


def test_vlm_perturbed_lighting():
    """Verify high-effort VLM rescues heavily dimmed + blue-tinted lighting where raw RGB fails."""
    print("=" * 90, flush=True)
    print("PERTURBED LIGHTING VLM TEST (ep2 hard: 0.30x dim + strong blue tint)", flush=True)
    with h5py.File(H5_PATH, "r") as f:
        g = f["episode_2"]
        goal = dec(g["setup"]["task_goal"][()])
        Kf = g["setup"]["front_camera_intrinsic"][()].astype(float)
        Kw = g["setup"]["wrist_camera_intrinsic"][()].astype(float)
        fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
        wr0 = pg.frame_from_h5(g["timestep_0"], "wrist", 0)
        # Apply harsh dim + blue tint perturbation to RGB
        def perturb(rgb):
            a = rgb.astype(float)
            a[..., 0] *= 0.25
            a[..., 1] *= 0.30
            a[..., 2] = np.clip(a[..., 2] * 0.55 + 35.0, 0, 255)
            return np.clip(a, 0, 255).astype(np.uint8)
        fr_p = pg.Frame(rgb=perturb(fr0.rgb), depth=fr0.depth, extrinsic=fr0.extrinsic, K=fr0.K, q=fr0.q, eef=fr0.eef, finger=fr0.finger, cam="front", step=0)
        wr_p = pg.Frame(rgb=perturb(wr0.rgb), depth=wr0.depth, extrinsic=wr0.extrinsic, K=wr0.K, q=wr0.q, eef=wr0.eef, finger=wr0.finger, cam="wrist", step=0)
        tr_clean = ButtonUnmaskTracker(goal, front_K=Kf, wrist_K=Kw)
        tr_clean.init_from_frame0(fr0, wr0)
        tr_pert = ButtonUnmaskTracker(goal, front_K=Kf, wrist_K=Kw)
        tr_pert.init_from_frame0(fr_p, wr_p)
        clean_map = {c.color: c.cube_id for c in tr_clean.cubes if c.color in tr_clean.target_colors}
        heur_pert = {c.color: c.cube_id for c in tr_pert.cubes if c.color in tr_pert.target_colors}
        print(f"  clean truth map: {clean_map}", flush=True)
        print(f"  heuristic under dim+tint: {heur_pert} (exact={heur_pert == clean_map})", flush=True)
        cache_dir = Path("<DEV_ROOT>/bus/work/ana/vlm_gate_a/ep2_dim_tint")
        budget = VLMBudget(max_calls=1, max_seconds=120.0, timeout=110, effort="high", cache_dir=cache_dir)
        ok_v, v_cols, v_map, v_why = vlm_bind_initial_cubes(
            budget, goal, tr_pert.cubes, fr_p.rgb, wr_p.rgb, log=lambda m: print("  " + m, flush=True)
        )
        # Match cube_ids by xy since ordering could differ slightly
        matched = 0
        for col, clean_cid in clean_map.items():
            clean_xy = next(c.xy for c in tr_clean.cubes if c.cube_id == clean_cid)
            if col in v_map:
                v_xy = next((c.xy for c in tr_pert.cubes if c.cube_id == v_map[col]), None)
                if v_xy is not None and np.linalg.norm(v_xy - clean_xy) < 0.03:
                    matched += 1
        print(f"  VLM under dim+tint: ok={ok_v} v_map={v_map} matched_by_xy={matched}/{len(clean_map)} stats={budget.stats()}", flush=True)


def main():
    test_vlm = "--vlm" in sys.argv
    only_ep = None
    for a in sys.argv[1:]:
        if a.startswith("--ep="):
            only_ep = a.split("=", 1)[1]
    tot_ok, tot_n = 0, 0
    max_btn_err = 0.0
    with h5py.File(H5_PATH, "r") as f:
        for epk in sorted(f.keys()):
            if only_ep and epk != only_ep:
                continue
            ok, n, be, _ = run_demo(f[epk], epk, test_vlm=test_vlm)
            tot_ok += ok
            tot_n += n
            max_btn_err = max(max_btn_err, be)
    print("=" * 90, flush=True)
    print(f"GATE A SUMMARY: {tot_ok}/{tot_n} targets tracked accurately | max_btn_err={max_btn_err*1000:.1f}mm", flush=True)
    if test_vlm and only_ep is None:
        test_vlm_perturbed_lighting()


if __name__ == "__main__":
    main()
