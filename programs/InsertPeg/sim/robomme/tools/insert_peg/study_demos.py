#!/usr/bin/env python3
"""M1 measurement & contact-sheet script for InsertPeg Plus demos."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_InsertPeg.h5")
OUT_DIR = Path("<DEV_RUNS_DIR>")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_episode(f, ep_name):
    g = f[ep_name]
    meta = json.loads(g["setup/episode_metadata"][()])
    goal = g["setup/task_goal"][()][0]
    if isinstance(goal, bytes):
        goal = goal.decode()
    tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(tkeys)
    is_vid = []
    subgoals = []
    grounded = []
    eefs = []
    fingers = []
    native_steps = []
    boundaries = []
    gripper_cmds = []
    for t in range(n):
        ts = g[f"timestep_{t}"]
        info = ts["info"]
        obs = ts["obs"]
        act = ts["action"]
        is_vid.append(bool(info["is_video_demo"][()]))
        sg = info["simple_subgoal"][()]
        if isinstance(sg, bytes):
            sg = sg.decode()
        gsg = info["grounded_subgoal"][()]
        if isinstance(gsg, bytes):
            gsg = gsg.decode()
        subgoals.append(sg)
        grounded.append(gsg)
        native_steps.append(int(info["native_control_step"][()]))
        boundaries.append(bool(info["is_subgoal_boundary"][()]))
        eefs.append(np.asarray(obs["eef_state"][()], dtype=float))
        gs = np.asarray(obs["gripper_state"][()], dtype=float)
        fingers.append(float(gs.mean()))
        ja = np.asarray(act["joint_action"][()], dtype=float)
        gripper_cmds.append(float(ja[-1]))

    is_vid = np.array(is_vid)
    eefs = np.array(eefs)
    fingers = np.array(fingers)
    gripper_cmds = np.array(gripper_cmds)
    nv = int(is_vid.sum())
    diff = meta.get("difficulty")
    seed = meta.get("seed")
    print(f"\n==================== {ep_name} ({diff}) ====================")
    print(f"seed={seed} total={n} video={nv} exec={n - nv} goal={goal!r}")
    non_oracle = {k: v for k, v in meta.items() if "oracle" not in k}
    print(f"metadata (non-oracle): {non_oracle}")

    prev_sg = None
    for t in range(n):
        if subgoals[t] != prev_sg or boundaries[t] or t in (0, nv - 1, nv, n - 1):
            phase = "VID" if is_vid[t] else "EXE"
            print(
                f"  t={t:4d} ({phase}, native={native_steps[t]:4d}, bnd={int(boundaries[t])}): "
                f"eef={np.round(eefs[t, :3], 4)} rpy={np.round(eefs[t, 3:], 3)} "
                f"f={fingers[t]:.4f} cmd_g={gripper_cmds[t]:+.1f} | {subgoals[t]} || {grounded[t]}"
            )
            prev_sg = subgoals[t]

    closed = fingers < 0.025
    for t in range(1, n):
        if closed[t] != closed[t - 1]:
            phase = "VID" if is_vid[t] else "EXE"
            lbl = "CLOSE" if closed[t] else "OPEN"
            print(
                f"  GRIPPER {lbl} at t={t} ({phase}, native={native_steps[t]}): "
                f"eef={np.round(eefs[t, :3], 4)} f={fingers[t]:.4f}"
            )

    exe_eef = eefs[nv:]
    if len(exe_eef) > 1:
        dp = np.linalg.norm(np.diff(exe_eef[:, :3], axis=0), axis=1)
        print(
            f"  EXE eef z min={exe_eef[:, 2].min():.4f} max={exe_eef[:, 2].max():.4f}, "
            f"step disp med={np.median(dp):.4f} p90={np.quantile(dp, 0.9):.4f} max={dp.max():.4f}"
        )
        print(
            f"  EXE x range=[{exe_eef[:, 0].min():.4f}, {exe_eef[:, 0].max():.4f}], "
            f"y range=[{exe_eef[:, 1].min():.4f}, {exe_eef[:, 1].max():.4f}]"
        )

    key_ts = sorted(
        set(
            [
                0,
                nv // 4,
                nv // 2,
                3 * nv // 4,
                nv - 1,
                nv,
                nv + (n - nv) // 4,
                nv + (n - nv) // 2,
                nv + 3 * (n - nv) // 4,
                n - 1,
            ]
        )
    )
    tiles_f, tiles_w = [], []
    for t in key_ts:
        ts = g[f"timestep_{t}"]
        fr_f = pg.frame_from_h5(ts, "front", step=t)
        sc_f = pg.detect(fr_f)
        fr_w = pg.frame_from_h5(ts, "wrist", step=t)
        sc_w = pg.detect(fr_w)
        ph = "VID" if t < nv else "EXE"
        print(
            f"  GEO t={t:4d} ({ph}): front n={len(sc_f.objects)} (drop={len(sc_f.dropped)}) | wrist n={len(sc_w.objects)}"
        )
        for ob in sc_f.objects:
            cname = ob.colour["name"]
            print(
                f"    F#{ob.id}: xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top:.3f} "
                f"area={ob.area * 1e4:.1f}cm2 L={ob.length * 100:.1f}cm W={ob.width * 100:.1f}cm "
                f"yaw={np.degrees(ob.yaw):+.0f}deg col={cname} kind={ob.kind} shape={ob.shape}"
            )
        for ob in sc_f.dropped:
            print(
                f"    F-drop: xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top:.3f} "
                f"area={ob.area * 1e4:.1f}cm2 kind={ob.kind}"
            )
        im_f = pg.draw_candidates(fr_f.rgb, sc_f.objects, scale=2)
        im_w = pg.draw_candidates(fr_w.rgb, sc_w.objects, scale=2)
        d = ImageDraw.Draw(im_f)
        d.rectangle([0, 0, 180, 18], fill=(0, 0, 0))
        tag = "V" if t < nv else "E"
        d.text((2, 2), f"{ep_name} t={t} ({tag}) n={len(sc_f.objects)}", fill=(255, 255, 255))
        tiles_f.append(im_f)
        tiles_w.append(im_w)

    sheet = Image.new("RGB", (len(tiles_f) * 512, 1024), "black")
    for j, (imf, imw) in enumerate(zip(tiles_f, tiles_w)):
        sheet.paste(imf, (j * 512, 0))
        sheet.paste(imw, (j * 512, 512))
    sheet.save(OUT_DIR / f"{ep_name}_sheet.jpg", quality=85)


with h5py.File(H5_PATH, "r") as f:
    for ep in sorted(f.keys()):
        analyze_episode(f, ep)
