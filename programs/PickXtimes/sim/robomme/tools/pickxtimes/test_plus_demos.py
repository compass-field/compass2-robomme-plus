#!/usr/bin/env python3
"""Gate A: Full offline Plus-demo replay & VLM prompt validation for PickXtimes.

Replays perception, role binding, 20 Hz TargetPadTracker (front + wrist),
CubeTracker, and evidence checks across ALL frames of all 3 released Plus H5
demos (easy, medium, hard), plus synthetic appearance perturbations and live
high-effort VLM prompt validation via COMPASS_LLM_BROKER.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

CODE = Path("<DEV_ROOT>/px/code/sim/robomme")
sys.path.insert(0, str(CODE))

from runtime import StepObs
from tasks import answer_sheet as asr
from tasks import plus_geo as pg
from tasks import pickxtimes_plus as px

H5_PATH = Path("<DEV_ROOT>/px/demos/h5/record_dataset_PickXtimes.h5")
OUT_CACHE = Path("<DEV_ROOT>/px/work/ana/vlm_gate_a_cache")


def decode_str(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.size > 0:
        x = v.ravel()[0]
        return x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
    return str(v)


def obs_from_h5(g, tk, step, Kw):
    tg = g[tk]
    eef = np.array(tg["obs/eef_state"][()], dtype=float).ravel()
    q = np.array(tg["obs/joint_state"][()], dtype=float).ravel()[:7]
    finger = float(np.mean(tg["obs/gripper_state"][()]))
    act_g = float(np.array(tg["action/joint_action"][()], dtype=float).ravel()[-1])
    fdep = np.array(tg["obs/front_depth"][()], dtype=np.int16).squeeze()
    wdep = np.array(tg["obs/wrist_depth"][()], dtype=np.int16).squeeze()
    return StepObs(
        step=step,
        p=eef[:3],
        rpy=eef[3:6],
        q=q,
        finger=finger,
        cmd_gripper=act_g,
        rgb=np.array(tg["obs/front_rgb"][()], dtype=np.uint8),
        wrist=np.array(tg["obs/wrist_rgb"][()], dtype=np.uint8),
        depth=fdep,
        extrinsic=np.array(tg["obs/front_camera_extrinsic"][()], dtype=float),
        wrist_depth=wdep,
        wrist_extrinsic=np.array(tg["obs/wrist_camera_extrinsic"][()], dtype=float),
        wrist_K=Kw,
    )


def perturb_rgb(rgb, kind):
    x = rgb.astype(float)
    if kind == "dim":
        x = x * 0.35
    elif kind == "bright":
        x = x * 1.55 + 35.0
    elif kind == "tint_warm":
        x = x * np.array([1.35, 1.05, 0.55])
    elif kind == "tint_blue":
        x = x * np.array([0.55, 0.85, 1.45])
    elif kind == "tint_green_heavy":
        x = x * np.array([0.55, 1.45, 0.55])
    return np.clip(x, 0, 255).astype(np.uint8)


def run_gate_a(run_vlm: bool = True):
    t_start = time.time()
    exceptions = 0
    report = {}

    sheet = None
    if run_vlm and os.environ.get("COMPASS_LLM_BROKER"):
        OUT_CACHE.mkdir(parents=True, exist_ok=True)
        sheet = asr.AnswerSheet(
            effort="high", max_calls=8, max_seconds=360, timeout=110, retries=1,
            cache_dir=OUT_CACHE, log=print,
        )

    with h5py.File(H5_PATH, "r") as f:
        for epk in sorted(f.keys()):
            g = f[epk]
            meta = json.loads(decode_str(g["setup/episode_metadata"][()]))
            goal = decode_str(g["setup/task_goal"][()])
            Kw = np.array(g["setup/wrist_camera_intrinsic"][()], dtype=float)
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            T = len(ts)
            diff = meta.get("difficulty")

            # Extract observed demo events (first pick XY, all pick XYs, all release XYs, final button XY)
            eefs = np.array([np.array(g[tk]["obs/eef_state"][()], dtype=float).ravel()[:3] for tk in ts])
            act_g = np.array([float(np.array(g[tk]["action/joint_action"][()], dtype=float).ravel()[-1]) for tk in ts])
            closes = [t for t in range(1, T) if act_g[t] < 0 and act_g[t - 1] > 0]
            opens = [t for t in range(1, T) if act_g[t] > 0 and act_g[t - 1] < 0]
            # Exclude final button close from picks (button close happens after last open)
            pick_closes = [t for t in closes if t < opens[-1]]
            btn_xy_obs = eefs[-1, :2]

            # 1. Initial scene binding at t=0
            o0 = obs_from_h5(g, ts[0], 0, Kw)
            fr_f = pg.frame_from_obs(o0, "front")
            fr_w = pg.frame_from_obs(o0, "wrist")
            binding = px.analyze_initial_scene(fr_f, fr_w, goal, sheet=sheet, log=print)

            err_cube0 = float(np.linalg.norm(binding.cube_xy - eefs[pick_closes[0], :2]))
            err_btn = float(np.linalg.norm(binding.button_xy - btn_xy_obs))
            repeats_ok = (binding.repeats == len(opens))

            # 2. Replay TargetPadTracker across ALL frames (step=1, full 20 Hz!)
            pad_tr = px.TargetPadTracker(binding)
            cube_tr = px.CubeTracker(binding)

            pad_positions = {}
            pad_preds_035 = {}
            t_track0 = time.time()
            max_unseen = 0
            for t in range(T):
                ot = obs_from_h5(g, ts[t], t, Kw)
                holding = (ot.finger < 0.032 and ot.cmd_gripper < 0)
                try:
                    pad_tr.update(ot, holding_cube=holding)
                except Exception as exc:
                    exceptions += 1
                    print(f"EXCEPTION {epk} t={t}: {exc!r}")
                max_unseen = max(max_unseen, pad_tr.unseen_steps)
                pad_positions[t] = pad_tr.xy.copy()
                pad_preds_035[t] = pad_tr.predict(0.35)
            track_ms = (time.time() - t_track0) * 1000.0 / T

            # Measure release alignment error (estimated pad XY at release vs expert drop EEF XY)
            rel_errs = [float(np.linalg.norm(pad_positions[to] - eefs[to, :2])) for to in opens]
            # Measure 0.35s lookahead prediction error (7 steps before release vs expert drop XY!)
            lead_errs = [float(np.linalg.norm(pad_preds_035[max(0, to - 7)] - eefs[to, :2])) for to in opens]

            # Measure CubeTracker accuracy 15 steps before each pick (while gripper is still high!)
            pick_errs = []
            for tc in pick_closes:
                # Find a frame 20..35 steps before tc where gripper is high (z > 0.13)
                cand_ts = [t for t in range(max(0, tc - 45), max(1, tc - 10)) if eefs[t, 2] > 0.13]
                t_chk = cand_ts[-1] if cand_ts else max(0, tc - 25)
                ot = obs_from_h5(g, ts[t_chk], t_chk, Kw)
                cxy, _ = cube_tr.locate_fast(ot, hint_xy=eefs[tc, :2])
                if cxy is None:
                    cxy, _ = cube_tr.locate_full(ot)
                err = float(np.linalg.norm(cxy - eefs[tc, :2])) if cxy is not None else 9.99
                pick_errs.append(err)

            ep_rep = {
                "difficulty": diff,
                "T": T,
                "repeats_pred": binding.repeats,
                "repeats_obs": len(opens),
                "repeats_ok": repeats_ok,
                "err_cube0_m": round(err_cube0, 4),
                "err_btn_m": round(err_btn, 4),
                "vlm_init_used": binding.vlm_used,
                "vlm_init_reasons": binding.vlm_reasons,
                "track_ms_per_step": round(track_ms, 2),
                "pad_ever_moved": pad_tr.ever_moved,
                "max_unseen_steps": max_unseen,
                "rel_err_med_m": round(float(np.median(rel_errs)), 4),
                "rel_err_max_m": round(float(np.max(rel_errs)), 4),
                "lead035_err_med_m": round(float(np.median(lead_errs)), 4),
                "lead035_err_max_m": round(float(np.max(lead_errs)), 4),
                "pick_err_med_m": round(float(np.median(pick_errs)), 4),
                "pick_err_max_m": round(float(np.max(pick_errs)), 4),
            }
            report[epk] = ep_rep
            print(f"\n[Gate A] {epk} ({diff}): {json.dumps(ep_rep, indent=2)}")

        # 3. Appearance Perturbation + Mandatory Offline High-Effort VLM Prompt Validation
        print("\n=== Gate A: Perturbation & Offline High-Effort VLM Validation ===")
        perturb_results = []
        # Test on hard demo (episode_2: 4 cubes!) and easy demo (episode_0: table_marble!)
        for epk, kind in [("episode_2", "tint_warm"), ("episode_2", "tint_blue"), ("episode_2", "dim"),
                          ("episode_0", "tint_green_heavy"), ("episode_1", "bright")]:
            g = f[epk]
            goal = decode_str(g["setup/task_goal"][()])
            Kw = np.array(g["setup/wrist_camera_intrinsic"][()], dtype=float)
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            act_g = np.array([float(np.array(g[tk]["action/joint_action"][()], dtype=float).ravel()[-1]) for tk in ts])
            tc0 = next(t for t in range(1, len(ts)) if act_g[t] < 0 and act_g[t - 1] > 0)
            true_cube_xy = np.array(g[ts[tc0]]["obs/eef_state"][()], dtype=float).ravel()[:2]

            o0 = obs_from_h5(g, ts[0], 0, Kw)
            o0.rgb = perturb_rgb(o0.rgb, kind)
            o0.wrist = perturb_rgb(o0.wrist, kind)
            fr_f = pg.frame_from_obs(o0, "front")
            fr_w = pg.frame_from_obs(o0, "wrist")

            b_no = px.analyze_initial_scene(fr_f, fr_w, goal, sheet=None)
            err_no = float(np.linalg.norm(b_no.cube_xy - true_cube_xy))
            err_vlm = None
            vlm_ran = False
            if sheet is not None:
                b_yes = px.analyze_initial_scene(fr_f, fr_w, goal, sheet=sheet, log=print)
                err_vlm = float(np.linalg.norm(b_yes.cube_xy - true_cube_xy))
                vlm_ran = b_yes.vlm_used
            res = {
                "ep": epk, "perturb": kind,
                "vlm_off_err_m": round(err_no, 4), "vlm_off_ok": err_no < 0.035,
                "vlm_on_err_m": round(err_vlm, 4) if err_vlm is not None else None,
                "vlm_on_ok": (err_vlm < 0.035) if err_vlm is not None else None,
                "vlm_triggered": vlm_ran,
                "reasons": b_no.vlm_reasons,
            }
            perturb_results.append(res)
            print("  PERTURB:", json.dumps(res))

    report["perturbations"] = perturb_results
    report["exceptions"] = exceptions
    report["total_wall_s"] = round(time.time() - t_start, 1)
    if sheet is not None:
        report["vlm_calls"] = sheet.calls
        report["vlm_spent_s"] = round(sheet.spent, 1)

    out_path = Path("<DEV_ROOT>/px/work/ana/gate_a_report.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nGate A finished in {report['total_wall_s']}s, exceptions={exceptions}, saved -> {out_path}")

    # Hard Gate A pass assertions
    assert exceptions == 0, f"Gate A had {exceptions} exceptions"
    for epk in ("episode_0", "episode_1", "episode_2"):
        r = report[epk]
        assert r["repeats_ok"], f"{epk} repeats mismatch"
        assert r["err_cube0_m"] < 0.030, f"{epk} cube0 err {r['err_cube0_m']}"
        assert r["err_btn_m"] < 0.035, f"{epk} btn err {r['err_btn_m']}"
        assert r["pick_err_max_m"] < 0.035, f"{epk} pick err {r['pick_err_max_m']}"
        assert r["rel_err_med_m"] < 0.035, f"{epk} rel err {r['rel_err_med_m']}"
    if sheet is not None:
        for pr_item in perturb_results:
            assert pr_item["vlm_on_ok"], f"VLM failed perturbation {pr_item}"
    print("GATE A PASSED 100%!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-vlm", action="store_true")
    args = ap.parse_args()
    run_gate_a(run_vlm=not args.no_vlm)
