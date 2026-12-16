#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay + Mandatory High-Effort VLM Prompt Validation (0 starts, no train_plan)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import vus_perception as vp

H5_PATH = Path("<DEV_ROOT>/vus/demos/h5/record_dataset_VideoUnmaskSwap.h5")
CACHE_DIR = Path("<DEV_ROOT>/vus/work/ana/gate_a_vlm_cache")


def apply_perturb(rgb: np.ndarray, depth: np.ndarray, kind: str, rng: np.random.Generator):
    r = rgb.astype(np.float32)
    d = depth.copy()
    if kind == "clean":
        return rgb, d
    if kind == "dim":
        r = r * 0.32
    elif kind == "tint_warm":
        r[..., 0] *= 1.35
        r[..., 1] *= 0.92
        r[..., 2] *= 0.55
    elif kind == "tint_blue":
        r[..., 0] *= 0.52
        r[..., 1] *= 0.88
        r[..., 2] *= 1.45
    elif kind == "low_contrast":
        r = 128.0 + (r - 128.0) * 0.35
    elif kind == "depth_noise":
        noise = rng.normal(0.0, 2.0, size=d.shape)
        d = np.clip(d.astype(np.float32) + noise, 0, 30000).astype(d.dtype)
    return np.clip(r, 0, 255).astype(np.uint8), d


def build_video_data_from_h5(g, sample_512=True, perturb="clean"):
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = np.array([int(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    n_vid = int((demo_flags == 1).sum())
    if sample_512 and n_vid > 512:
        vid_idx = np.linspace(0, n_vid - 1, 512).round().astype(int).tolist()
    else:
        vid_idx = list(range(n_vid))
    # Append reset frame (n_vid) matching write_layout_dump
    all_idx = vid_idx + [n_vid]

    rng = np.random.default_rng(42)
    f_rgb, f_dep, f_ext = [], [], []
    w_rgb, w_dep, w_ext = [], [], []
    eefs, joints, fingers = [], [], []
    for t in all_idx:
        o = g[f"timestep_{t}/obs"]
        fr, fd = apply_perturb(o["front_rgb"][()], o["front_depth"][()].squeeze(), perturb, rng)
        wr, wd = apply_perturb(o["wrist_rgb"][()], o["wrist_depth"][()].squeeze(), perturb, rng)
        f_rgb.append(fr)
        f_dep.append(fd)
        f_ext.append(o["front_camera_extrinsic"][()])
        w_rgb.append(wr)
        w_dep.append(wd)
        w_ext.append(o["wrist_camera_extrinsic"][()])
        eefs.append(o["eef_state"][()])
        joints.append(o["joint_state"][()])
        fingers.append(float(o["gripper_state"][()][0]))

    video_data = {
        "front_rgb": np.stack(f_rgb),
        "front_depth": np.stack(f_dep),
        "front_ext": np.stack(f_ext).astype(np.float32),
        "front_K": np.asarray(g["setup/front_camera_intrinsic"][()], dtype=np.float32),
        "wrist_rgb": np.stack(w_rgb),
        "wrist_depth": np.stack(w_dep),
        "wrist_ext": np.stack(w_ext).astype(np.float32),
        "wrist_K": np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=np.float32),
        "eef": np.stack(eefs).astype(np.float32),
        "joints": np.stack(joints).astype(np.float32),
        "finger": np.array(fingers, dtype=np.float32),
        "src_index": np.array(all_idx, dtype=int),
    }
    return video_data, n_vid, n


def extract_expert_picks(g, n_vid, n):
    prev_sg = None
    runs = []
    s0 = n_vid
    for t in range(n_vid, n):
        sg = g[f"timestep_{t}/info/simple_subgoal"][()]
        if isinstance(sg, bytes):
            sg = sg.decode("utf-8", "replace")
        if sg != prev_sg:
            if prev_sg is not None:
                runs.append((prev_sg, s0, t - 1))
            prev_sg, s0 = sg, t
    runs.append((prev_sg, s0, n - 1))

    picks = []
    for sg, a, b in runs:
        if not sg.startswith("pick up"):
            continue
        ees = np.stack([g[f"timestep_{t}/obs/eef_state"][()] for t in range(a, b + 1)])
        pick_xy = ees[int(np.argmin(ees[:, 2])), :2]
        want_col = next((c for c in ("red", "green", "blue", "yellow", "orange", "purple", "white", "black") if c in sg), "?")
        picks.append((want_col, pick_xy))
    return picks


def eval_demo(g, ep_name: str, perturb: str, use_vlm: bool):
    goal = g["setup/task_goal"][()]
    if isinstance(goal, np.ndarray):
        goal = goal[0]
    if isinstance(goal, bytes):
        goal = goal.decode("utf-8", "replace")

    t0 = time.time()
    video_data, n_vid, n = build_video_data_from_h5(g, sample_512=True, perturb=perturb)
    parsed_groups, parse_uncertain, _ = vp.parse_instruction(goal)
    unmask_info = vp.find_unmask_and_cover(video_data, log=lambda m: None)
    cubes = unmask_info["cubes"]

    calls = []
    chosen_groups = [{"color": pg.color, "pick_all": pg.pick_all, "cube_ids": [c.cid for c in cubes if c.color == pg.color]} for pg in parsed_groups]
    vlm_color_map = {}
    vlm_ok = False
    if use_vlm:
        vlm_out = vp.verify_unmask_binding_vlm(
            goal, video_data, unmask_info,
            calls_list=calls, max_calls=4, cache_dir=CACHE_DIR / f"{ep_name}_{perturb}", log=lambda m: None,
        )
        if vlm_out is not None and vlm_out.get("confidence") in ("high", "medium"):
            vlm_ok = True
            for item in vlm_out.get("cube_colors", []):
                vlm_color_map[int(item["id"])] = vp.canon_color(item["color"])
            chosen_groups = [
                {"color": vp.canon_color(grp["color"]), "pick_all": bool(grp["pick_all"]), "cube_ids": [int(x) for x in grp["cube_ids"]]}
                for grp in vlm_out["pick_groups"]
            ]

    cid_to_cube = {c.cid: c for c in cubes}
    for grp in chosen_groups:
        if not grp["cube_ids"] and cubes:
            grp["cube_ids"] = [vp.pick_best_cube_for_color(cubes, grp["color"]).cid]
        elif not grp.get("pick_all", False) and len(grp["cube_ids"]) > 1:
            sub = [cid_to_cube[x] for x in grp["cube_ids"] if x in cid_to_cube]
            if sub:
                grp["cube_ids"] = [vp.pick_best_cube_for_color(sub, grp["color"]).cid]
    tracker = vp.ContainerTracker(unmask_info, K_f=video_data["front_K"], K_w=video_data["wrist_K"])
    if vlm_color_map:
        tracker.update_colors_from_vlm(vlm_color_map)
    tracker.track_video(video_data, cover_i=unmask_info["cover_i"])

    # Continue live tracking through exec steps n_vid+1 .. 825 (until settled!)
    rng = np.random.default_rng(99)
    still = 0
    settle_exec = None
    for t in range(n_vid + 1, min(n_vid + 85, n)):
        o = g[f"timestep_{t}/obs"]
        _, fd = apply_perturb(o["front_rgb"][()], o["front_depth"][()].squeeze(), perturb, rng)
        _, wd = apply_perturb(o["wrist_rgb"][()], o["wrist_depth"][()].squeeze(), perturb, rng)
        info = tracker.step_frame(t, fd, o["front_camera_extrinsic"][()], wd, o["wrist_camera_extrinsic"][()], eef_p=o["eef_state"][()])
        if info["max_move"] < 0.0025:
            still += 1
            if still >= 4 and settle_exec is None:
                settle_exec = t - n_vid
                break
        else:
            still = 0

    # Compare planned target sequence against expert picks!
    cid_to_tid = {tr.cid: tid for tid, tr in tracker.tracks.items() if tr.cid is not None}
    expert_picks = extract_expert_picks(g, n_vid, n)

    # Check group-by-group matching (for pick_all groups, any permutation of those tids matching expert xy set is valid!)
    ei = 0
    matched_picks = 0
    errors = []
    for grp in chosen_groups:
        tids = [cid_to_tid[c] for c in grp["cube_ids"] if c in cid_to_tid]
        exp_slice = []
        while ei < len(expert_picks) and expert_picks[ei][0] == grp["color"]:
            exp_slice.append(expert_picks[ei])
            ei += 1
            if not grp["pick_all"]:
                break
        if len(tids) != len(exp_slice):
            errors.append(f"group {grp['color']}: pred_n={len(tids)} vs exp_n={len(exp_slice)}")
            continue
        # Match predicted tid xy set to expert xy set
        used_e = set()
        for tid in tids:
            txy = tracker.tracks[tid].xy
            best_j = min((j for j in range(len(exp_slice)) if j not in used_e),
                         key=lambda j: float(np.linalg.norm(txy - exp_slice[j][1])))
            dist = float(np.linalg.norm(txy - exp_slice[best_j][1]))
            if dist < 0.028:
                matched_picks += 1
                used_e.add(best_j)
            else:
                errors.append(f"group {grp['color']} tid={tid}: dist={dist*1000:.1f}mm")

    wall = time.time() - t0
    vlm_s = sum(c["wall_s"] for c in calls)
    th = tracker.health()
    return {
        "ep": ep_name,
        "perturb": perturb,
        "vlm": use_vlm,
        "vlm_ok": vlm_ok,
        "vlm_s": round(vlm_s, 1),
        "matched": matched_picks,
        "total": len(expert_picks),
        "ok": matched_picks == len(expert_picks) and len(errors) == 0,
        "settle_exec": settle_exec,
        "max_unseen": max(th["unseen"].values()) if th["unseen"] else -1,
        "merges": th["merges"],
        "wall_s": round(wall, 1),
        "errors": errors,
    }


def main():
    results = []
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys())
        # 1. Clean 512-sampled replay on all 3 demos (VLM-off and VLM-on)
        print("=== Gate A.1: Clean 512-sampled Plus Demo Replay (VLM-off vs VLM-on effort=high) ===")
        for ek in eps:
            for use_vlm in (False, True):
                r = eval_demo(f[ek], ek, "clean", use_vlm)
                results.append(r)
                print(f"  {r['ep']} clean vlm={str(r['vlm']):5s}: {r['matched']}/{r['total']} ok={r['ok']} settle={r['settle_exec']} max_unseen={r['max_unseen']} vlm_s={r['vlm_s']}s wall={r['wall_s']}s err={r['errors']}")

        # 2. Perturbed appearance + depth noise replay (VLM-off vs VLM-on ablation on hard lighting!)
        print("\n=== Gate A.2: Perturbed Plus Demo Replay (VLM-off vs VLM-on ablation) ===")
        for pert in ("dim", "tint_warm", "tint_blue", "low_contrast", "depth_noise"):
            for ek in eps:
                for use_vlm in (False, True):
                    # Skip VLM on depth_noise (identical RGB)
                    if pert == "depth_noise" and use_vlm:
                        continue
                    r = eval_demo(f[ek], ek, pert, use_vlm)
                    results.append(r)
                    print(f"  {r['ep']} {pert:12s} vlm={str(r['vlm']):5s}: {r['matched']}/{r['total']} ok={r['ok']} vlm_ok={r['vlm_ok']} vlm_s={r['vlm_s']}s err={r['errors']}")

    # Summary
    off_app = [r for r in results if not r["vlm"] and r["perturb"] in ("dim", "tint_warm", "tint_blue", "low_contrast")]
    on_app = [r for r in results if r["vlm"] and r["perturb"] in ("dim", "tint_warm", "tint_blue", "low_contrast")]
    clean_on = [r for r in results if r["vlm"] and r["perturb"] == "clean"]
    print("\n=== GATE A SUMMARY ===")
    print(f"Clean 512-sampled (VLM-on):     {sum(r['ok'] for r in clean_on)}/{len(clean_on)} episodes ({sum(r['matched'] for r in clean_on)}/{sum(r['total'] for r in clean_on)} picks)")
    print(f"Hard Lighting (VLM-off HSV):    {sum(r['ok'] for r in off_app)}/{len(off_app)} episodes ({sum(r['matched'] for r in off_app)}/{sum(r['total'] for r in off_app)} picks)")
    print(f"Hard Lighting (VLM-on high):    {sum(r['ok'] for r in on_app)}/{len(on_app)} episodes ({sum(r['matched'] for r in on_app)}/{sum(r['total'] for r in on_app)} picks)")
    out_p = Path("<DEV_ROOT>/vus/work/ana/gate_a_results.json")
    out_p.write_text(json.dumps(results, indent=1))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
