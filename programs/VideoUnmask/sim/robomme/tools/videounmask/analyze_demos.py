#!/usr/bin/env python3
"""Deep quantitative and visual dissection of RoboMME-Plus VideoUnmask H5 demos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from tasks import plus_geo as pg  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vu/demos/h5/record_dataset_VideoUnmask.h5")
OUT_DIR = Path("<DEV_ROOT>/vu/work/ana/m1_demos")


def _decode(val):
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return _decode(val.item())
        return [_decode(x) for x in val]
    return val


def make_sheet(frames: list[tuple[str, np.ndarray]], cols: int = 6, tile: int = 256) -> Image.Image:
    if not frames:
        return Image.new("RGB", (tile, tile), (0, 0, 0))
    rows = (len(frames) + cols - 1) // cols
    bar = 18
    canvas = Image.new("RGB", (cols * tile, rows * (tile + bar)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (label, img_arr) in enumerate(frames):
        r, c = divmod(i, cols)
        im = Image.fromarray(img_arr)
        if im.size != (tile, tile):
            im = im.resize((tile, tile))
        canvas.paste(im, (c * tile, r * (tile + bar) + bar))
        draw.text((c * tile + 4, r * (tile + bar) + 2), label[:36], fill=(255, 255, 100))
    return canvas


def inspect_h5():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    with h5py.File(H5_PATH, "r") as f:
        print("H5 top-level keys:", list(f.keys()))
        for ep_key in sorted(f.keys()):
            g = f[ep_key]
            print(f"\n==================== {ep_key} ====================")
            setup = {}
            if "setup" in g:
                for k, v in g["setup"].attrs.items():
                    setup[f"attr:{k}"] = _decode(v)
                for k in g["setup"].keys():
                    arr = g["setup"][k][()]
                    if isinstance(arr, np.ndarray) and arr.size > 16:
                        setup[k] = f"shape={arr.shape} dtype={arr.dtype}"
                    else:
                        setup[k] = _decode(arr)
            for k, v in g.attrs.items():
                setup[f"ep_attr:{k}"] = _decode(v)
            print("SETUP:", json.dumps(setup, indent=2, default=str))

            ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            n = len(ts_keys)
            print(f"Total timesteps: {n}")

            is_demo = []
            native_step = []
            subgoals = []
            eefs = []
            fingers = []
            cmd_grip = []
            front_rgbs = []
            wrist_rgbs = []
            front_depths = []
            front_exts = []

            for tk in ts_keys:
                tg = g[tk]
                obs = tg["obs"]
                act = tg["action"]
                inf = tg["info"]

                dflag = bool(_decode(inf["is_video_demo"][()])) if "is_video_demo" in inf else False
                is_demo.append(dflag)
                nstep = int(inf["native_control_step"][()]) if "native_control_step" in inf else -1
                native_step.append(nstep)
                sg = ""
                for sgk in ("simple_subgoal", "subgoal", "grounded_subgoal", "subgoal_text"):
                    if sgk in inf:
                        sg = str(_decode(inf[sgk][()]))
                        break
                subgoals.append(sg)

                eefs.append(np.asarray(obs["eef_state"][()], dtype=float).reshape(-1))
                gs = np.asarray(obs["gripper_state"][()], dtype=float).reshape(-1)
                fingers.append(float(np.mean(gs)))
                ja = np.asarray(act["joint_action"][()], dtype=float).reshape(-1)
                cmd_grip.append(float(ja[-1]))
                front_rgbs.append(np.asarray(obs["front_rgb"][()]))
                wrist_rgbs.append(np.asarray(obs["wrist_rgb"][()]))
                front_depths.append(np.asarray(obs["front_depth"][()]))
                front_exts.append(np.asarray(obs["front_camera_extrinsic"][()], dtype=float))

            if n > 0:
                print("Sample timestep_0 keys:",
                      "obs:", list(g[ts_keys[0]]["obs"].keys()),
                      "action:", list(g[ts_keys[0]]["action"].keys()),
                      "info:", list(g[ts_keys[0]]["info"].keys()))
                for k in g[ts_keys[0]]["info"].keys():
                    print(f"  info[{k}] @t=0:", _decode(g[ts_keys[0]]["info"][k][()]))

            eefs = np.array(eefs)
            fingers = np.array(fingers)
            cmd_grip = np.array(cmd_grip)
            demo_idx = [i for i, d in enumerate(is_demo) if d]
            exec_idx = [i for i, d in enumerate(is_demo) if not d]
            print(f"Video demo frames: {len(demo_idx)} ({demo_idx[0] if demo_idx else None}..{demo_idx[-1] if demo_idx else None})")
            print(f"Exec frames: {len(exec_idx)} ({exec_idx[0] if exec_idx else None}..{exec_idx[-1] if exec_idx else None})")

            # Subgoal transitions
            sg_trans = []
            prev_sg = None
            for i, sg in enumerate(subgoals):
                if sg != prev_sg:
                    sg_trans.append((i, is_demo[i], native_step[i], sg))
                    prev_sg = sg
            print("Subgoal transitions:")
            for t, d, ns, sg in sg_trans:
                print(f"  t={t:4d} demo={str(d):5s} native={ns:4d} eef={np.round(eefs[t, :3], 3).tolist()} finger={fingers[t]:.4f} | {sg}")

            # Gripper transitions during execution
            print("Gripper events during exec (cmd_grip sign changes & finger thresholds):")
            if exec_idx:
                prev_c = np.sign(cmd_grip[exec_idx[0]])
                for t in exec_idx:
                    c = np.sign(cmd_grip[t])
                    if c != prev_c and c != 0:
                        print(f"  t={t:4d} (exec+{t-exec_idx[0]:3d}) cmd_grip {prev_c:+.0f}->{c:+.0f} eef={np.round(eefs[t, :3], 3).tolist()} rpy={np.round(eefs[t, 3:6], 2).tolist()} finger={fingers[t]:.4f}")
                        prev_c = c
                # Also print local minima of z and maxima of z during exec
                ex_eef = eefs[exec_idx]
                print(f"  Exec TCP x=[{ex_eef[:,0].min():.3f}, {ex_eef[:,0].max():.3f}] "
                      f"y=[{ex_eef[:,1].min():.3f}, {ex_eef[:,1].max():.3f}] "
                      f"z=[{ex_eef[:,2].min():.3f}, {ex_eef[:,2].max():.3f}] "
                      f"finger=[{fingers[exec_idx].min():.4f}, {fingers[exec_idx].max():.4f}]")

            # RGB brightness / tint / perceptual stats
            f0 = front_rgbs[demo_idx[0]] if demo_idx else front_rgbs[0]
            fe = front_rgbs[exec_idx[0]] if exec_idx else front_rgbs[-1]
            print(f"  Front RGB mean@t0={f0.mean(axis=(0,1)).round(1).tolist()} std={f0.std(axis=(0,1)).round(1).tolist()}")
            print(f"  Front RGB mean@exec0={fe.mean(axis=(0,1)).round(1).tolist()} std={fe.std(axis=(0,1)).round(1).tolist()}")
            # Check extrinsic constancy across video and exec
            ext_diff = np.max(np.abs(np.array(front_exts) - front_exts[0]))
            print(f"  Front extrinsic max diff across episode: {ext_diff:.6f}")

            # Run plus_geo on key timestamps across video_demo and exec_start
            sample_ts = []
            if demo_idx:
                # Sample ~16 frames across video_demo + exec_start
                step_d = max(1, len(demo_idx) // 16)
                sample_ts.extend(demo_idx[::step_d])
                if demo_idx[-1] not in sample_ts:
                    sample_ts.append(demo_idx[-1])
            if exec_idx:
                sample_ts.append(exec_idx[0])
                if len(exec_idx) > 10:
                    sample_ts.append(exec_idx[10])

            print("plus_geo summary on sampled frames (default vs white_balance=True):")
            for t in sample_ts:
                fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
                sc = pg.detect(fr)
                sc_wb = pg.detect(fr, white_balance=True)
                cols = [f"{o.id}:{o.colour['name']}(h={o.top:.3f},a={o.area*1e4:.1f},xy=({o.xy[0]:+.2f},{o.xy[1]:+.2f}))" for o in sc.objects]
                wb_cols = [o.colour['name'] for o in sc_wb.objects]
                tag = "DEMO" if is_demo[t] else "EXEC"
                print(f"  t={t:4d} [{tag}] n={len(sc.objects)} drop={len(sc.dropped)} wb={wb_cols}")
                if t in (demo_idx[0] if demo_idx else -1,
                         demo_idx[len(demo_idx)//4] if demo_idx else -1,
                         demo_idx[len(demo_idx)//2] if demo_idx else -1,
                         demo_idx[-1] if demo_idx else -1,
                         exec_idx[0] if exec_idx else -1):
                    for cstr in cols:
                        print(f"      {cstr}")
                    if sc.dropped:
                        dstr = [f"drop:{o.kind}(h={o.top:.3f},a={o.area*1e4:.1f},xy=({o.xy[0]:+.2f},{o.xy[1]:+.2f}),col={o.colour['name']})" for o in sc.dropped]
                        print(f"      DROPPED: {dstr}")

            # Save contact sheets: conditioning video (up to 24 frames) and execution (up to 24 frames)
            if demo_idx:
                d_pick = np.linspace(demo_idx[0], demo_idx[-1], min(24, len(demo_idx)), dtype=int)
                make_sheet([(f"t={t} d", front_rgbs[t]) for t in d_pick], cols=6).save(OUT_DIR / f"{ep_key}_demo_front.jpg", quality=88)
            if exec_idx:
                e_pick = np.linspace(exec_idx[0], exec_idx[-1], min(24, len(exec_idx)), dtype=int)
                make_sheet([(f"t={t} e+{t-exec_idx[0]} z={eefs[t,2]:.2f} g={fingers[t]:.3f}", front_rgbs[t]) for t in e_pick], cols=6).save(OUT_DIR / f"{ep_key}_exec_front.jpg", quality=88)
                make_sheet([(f"t={t} e+{t-exec_idx[0]} z={eefs[t,2]:.2f} g={fingers[t]:.3f}", wrist_rgbs[t]) for t in e_pick], cols=6).save(OUT_DIR / f"{ep_key}_exec_wrist.jpg", quality=88)

            summary[ep_key] = {
                "n_total": n,
                "n_demo": len(demo_idx),
                "n_exec": len(exec_idx),
                "setup": setup,
                "subgoals": sg_trans,
            }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\nSaved summary and contact sheets to", OUT_DIR)


if __name__ == "__main__":
    inspect_h5()
