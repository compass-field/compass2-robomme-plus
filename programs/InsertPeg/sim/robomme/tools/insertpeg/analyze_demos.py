#!/usr/bin/env python3
"""Deep quantitative and visual dissection of InsertPeg Plus H5 demos (M1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tasks import plus_geo as pg
from tasks.answer_sheet import gripper_events


H5_PATH = Path("<DEV_ROOT>/ip/demos/h5/record_dataset_InsertPeg.h5")
OUT_DIR = Path("<DEV_ROOT>/ip/work/ana/demos")


def _dec(x):
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    if isinstance(x, np.ndarray) and x.dtype.kind in ("S", "O"):
        return [_dec(v) for v in x.ravel()]
    return x


def _make_contact_sheet(frames_labeled, out_path: Path, cols: int = 4, size: int = 256):
    if not frames_labeled:
        return
    rows = (len(frames_labeled) + cols - 1) // cols
    cell_w = size * 2 + 4
    cell_h = size + 24
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, front, wrist) in enumerate(frames_labeled):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        draw.text((x0 + 4, y0 + 4), label, fill=(255, 255, 160))
        if front is not None:
            canvas.paste(Image.fromarray(front).resize((size, size)), (x0, y0 + 20))
        if wrist is not None:
            canvas.paste(Image.fromarray(wrist).resize((size, size)), (x0 + size + 2, y0 + 20))
    canvas.save(out_path)


def analyze_episode(ep_grp, ep_name: str):
    setup = ep_grp["setup"]
    diff = _dec(setup["difficulty"][()])
    seed = int(setup["seed"][()])
    goal = _dec(setup["task_goal"][()])
    meta = json.loads(_dec(setup["episode_metadata"][()]))
    ts_keys = sorted([k for k in ep_grp.keys() if k.startswith("timestep_")],
                     key=lambda s: int(s.split("_")[1]))
    n = len(ts_keys)

    is_vid = np.zeros(n, dtype=bool)
    eef = np.zeros((n, 6), dtype=float)
    q = np.zeros((n, 7), dtype=float)
    grip = np.zeros((n, 2), dtype=float)
    act_grip = np.zeros(n, dtype=float)
    subgoals = []
    native_steps = np.zeros(n, dtype=int)
    wp_valid = np.zeros(n, dtype=bool)
    wp_act = np.zeros((n, 7), dtype=float)

    for i, k in enumerate(ts_keys):
        t = ep_grp[k]
        info = t["info"]
        obs = t["obs"]
        act = t["action"]
        is_vid[i] = bool(info["is_video_demo"][()])
        eef[i] = np.asarray(obs["eef_state"][()], dtype=float).ravel()[:6]
        q[i] = np.asarray(obs["joint_state"][()], dtype=float).ravel()[:7]
        grip[i] = np.asarray(obs["gripper_state"][()], dtype=float).ravel()[:2]
        act_grip[i] = float(np.asarray(act["joint_action"][()], dtype=float).ravel()[-1])
        sg = _dec(info["simple_subgoal"][()]) if "simple_subgoal" in info else ""
        if isinstance(sg, list):
            sg = sg[0] if sg else ""
        subgoals.append(str(sg))
        if "native_control_step" in info:
            native_steps[i] = int(info["native_control_step"][()])
        if "waypoint_action_valid" in act:
            wp_valid[i] = bool(act["waypoint_action_valid"][()])
            if wp_valid[i]:
                wp_act[i] = np.asarray(act["waypoint_action"][()], dtype=float).ravel()[:7]

    vid_idx = np.where(is_vid)[0]
    exe_idx = np.where(~is_vid)[0]
    v0, v1 = int(vid_idx[0]), int(vid_idx[-1])
    e0, e1 = int(exe_idx[0]), int(exe_idx[-1])

    print(f"\n==================== {ep_name} ({diff}, seed={seed}) ====================")
    print(f"goal: {goal}")
    print(f"total={n} | video=[{v0}..{v1}] ({len(vid_idx)} frames) | exec=[{e0}..{e1}] ({len(exe_idx)} frames)")
    print(f"meta: {json.dumps(meta)}")

    # Print subgoal transitions
    print("Subgoal transitions:")
    prev = None
    for i, sg in enumerate(subgoals):
        if sg != prev:
            phase = "VID" if is_vid[i] else "EXE"
            print(f"  t={i:4d} ({phase}, native={native_steps[i]:4d}): {sg!r} | eef={np.round(eef[i], 4).tolist()} finger={grip[i,0]:.4f}")
            prev = sg

    # Gripper events in video and exec
    ev_vid = gripper_events(grip[vid_idx, 0])
    ev_exe = gripper_events(grip[exe_idx, 0])
    print("Video gripper events (local idx -> global t):")
    for lt, kind in ev_vid:
        gt = v0 + lt
        print(f"  t={gt:4d} (v+{lt:3d}) {kind:7s} eef={np.round(eef[gt], 4).tolist()} finger={grip[gt,0]:.4f} q={np.round(q[gt], 3).tolist()}")
    print("Exec gripper events (local idx -> global t):")
    for lt, kind in ev_exe:
        gt = e0 + lt
        print(f"  t={gt:4d} (e+{lt:3d}) {kind:7s} eef={np.round(eef[gt], 4).tolist()} finger={grip[gt,0]:.4f} q={np.round(q[gt], 3).tolist()}")

    # Print waypoints in video & exec
    print("Waypoints (distinct consecutive):")
    last_wp = None
    for i in range(n):
        if wp_valid[i]:
            w = np.round(wp_act[i], 4)
            if last_wp is None or np.linalg.norm(w[:6] - last_wp[:6]) > 1e-3 or abs(w[6] - last_wp[6]) > 0.1:
                phase = "VID" if is_vid[i] else "EXE"
                print(f"  t={i:4d} ({phase}): wp={w.tolist()} | cur_eef={np.round(eef[i], 4).tolist()}")
                last_wp = w

    # Motion analysis in exec phase
    exe_eef = eef[exe_idx]
    exe_q = q[exe_idx]
    dp = np.linalg.norm(np.diff(exe_eef[:, :3], axis=0), axis=1)
    dq = np.max(np.abs(np.diff(exe_q, axis=0)), axis=1)
    print(f"Exec motion stats: max_step_dp={dp.max():.4f}m med_dp={np.median(dp):.4f}m max_dq={dq.max():.4f}rad")
    print(f"Exec EEF start={np.round(exe_eef[0], 4).tolist()} end={np.round(exe_eef[-1], 4).tolist()}")
    print(f"Exec final 5 frames eef_xyz & finger:")
    for j in range(max(0, len(exe_idx) - 5), len(exe_idx)):
        gt = exe_idx[j]
        print(f"  t={gt:4d} (e+{j:3d}): eef={np.round(eef[gt], 4).tolist()} finger={grip[gt,0]:.4f} act_g={act_grip[gt]:.2f}")

    # Scene geometry via plus_geo at video start (v0) and exec start (e0)
    for tag, idx in [("vid_start", v0), ("exec_start", e0)]:
        fr_f = pg.frame_from_h5(ep_grp[f"timestep_{idx}"], "front", idx)
        fr_w = pg.frame_from_h5(ep_grp[f"timestep_{idx}"], "wrist", idx)
        sc_f = pg.detect(fr_f)
        sc_f_wb = pg.detect(fr_f, white_balance=True)
        sc_both = pg.detect_views([fr_f, fr_w])
        print(f"plus_geo @ {tag} (t={idx}): front={len(sc_f.objects)} objs (plane={sc_f.plane}), both={len(sc_both.objects)} objs")
        for ob in sc_f.objects:
            print(f"  [front] id={ob.id} xy=({ob.xy[0]:+.4f},{ob.xy[1]:+.4f}) top={ob.top:.4f} L={ob.length:.4f} W={ob.width:.4f} "
                  f"area={ob.area:.2f}cm2 yaw={np.degrees(ob.yaw):+.1f}deg shape={ob.shape} kind={ob.kind} col={ob.colour.get('name')} rgb={ob.colour.get('rgb')}")
        for ob in sc_f.dropped:
            print(f"  [front DROP] id={ob.id} xy=({ob.xy[0]:+.4f},{ob.xy[1]:+.4f}) top={ob.top:.4f} L={ob.length:.4f} W={ob.width:.4f} "
                  f"area={ob.area:.2f}cm2 kind={ob.kind} col={ob.colour.get('name')}")
        # Compare RGB brightness
        rgb = np.asarray(ep_grp[f"timestep_{idx}"]["obs/front_rgb"][()])
        print(f"  RGB stats @ {tag}: mean={rgb.mean():.1f} p95={np.percentile(rgb, 95):.1f} sat_mean={(rgb.max(-1)-rgb.min(-1)).mean():.1f}")

    # Save contact sheets for video & exec
    vid_picks = np.linspace(v0, v1, min(16, len(vid_idx)), dtype=int).tolist()
    for lt, _ in ev_vid:
        for d in (-5, 0, 5):
            tt = int(np.clip(v0 + lt + d, v0, v1))
            if tt not in vid_picks:
                vid_picks.append(tt)
    vid_picks = sorted(set(vid_picks))[:20]

    exe_picks = np.linspace(e0, e1, min(16, len(exe_idx)), dtype=int).tolist()
    for lt, _ in ev_exe:
        for d in (-5, 0, 5):
            tt = int(np.clip(e0 + lt + d, e0, e1))
            if tt not in exe_picks:
                exe_picks.append(tt)
    exe_picks = sorted(set(exe_picks))[:20]

    def _load_pair(t):
        o = ep_grp[f"timestep_{t}"]["obs"]
        return np.asarray(o["front_rgb"][()]), np.asarray(o["wrist_rgb"][()])

    vid_sheet = [(f"t={t} (v+{t-v0}) z={eef[t,2]:.2f} g={grip[t,0]:.3f}", *_load_pair(t)) for t in vid_picks]
    exe_sheet = [(f"t={t} (e+{t-e0}) z={eef[t,2]:.2f} g={grip[t,0]:.3f}", *_load_pair(t)) for t in exe_picks]
    _make_contact_sheet(vid_sheet, OUT_DIR / f"{ep_name}_{diff}_video.jpg", cols=4, size=224)
    _make_contact_sheet(exe_sheet, OUT_DIR / f"{ep_name}_{diff}_exec.jpg", cols=4, size=224)

    # Also save candidate overlay at v0 and e0
    for tag, idx in [("v0", v0), ("e0", e0)]:
        fr_f = pg.frame_from_h5(ep_grp[f"timestep_{idx}"], "front", idx)
        sc_f = pg.detect(fr_f)
        img = pg.draw_candidates(fr_f.rgb, sc_f.objects)
        img.save(OUT_DIR / f"{ep_name}_{diff}_{tag}_geo.png")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(H5_PATH, "r") as f:
        for ep_name in sorted(f.keys()):
            analyze_episode(f[ep_name], ep_name)


if __name__ == "__main__":
    main()
