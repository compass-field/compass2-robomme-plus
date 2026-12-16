#!/usr/bin/env python3
"""M1 Deep Quantitative & Visual Demo Dissection for RoboMME-Plus VideoPlaceOrder."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import plus_geo as pg  # noqa: E402
from tasks.answer_sheet import gripper_events  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vpo/demos/h5/record_dataset_VideoPlaceOrder.h5")
OUT_DIR = Path("<DEV_ROOT>/vpo/work/ana/m1")


def _dec(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 1:
        return [_dec(x) for x in v.tolist()]
    return v


def _world_xyz_map(fr, K):
    """Return (H, W, 3) world coordinates from depth frame (depth in mm or m)."""
    d = np.asarray(fr.depth, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    if d.max() > 10.0:
        d = d * 1e-3
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xc = (u - cx) * d / fx
    yc = (v - cy) * d / fy
    pts_c = np.stack([xc, yc, d], axis=-1)
    R = fr.extrinsic[:3, :3]
    t = fr.extrinsic[:3, 3]
    pts_w = np.einsum("ji,hwj->hwi", R, pts_c - t)
    return pts_w


def _make_grid(images_with_labels, cols=4, scale=1, pad=4):
    if not images_with_labels:
        return None
    w0, h0 = images_with_labels[0][0].size
    w, h = w0 * scale, h0 * scale
    rows = (len(images_with_labels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + 18 + pad) + pad), (25, 25, 25))
    draw = ImageDraw.Draw(canvas)
    for idx, (im, lab) in enumerate(images_with_labels):
        r, c = divmod(idx, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + 18 + pad)
        if scale != 1:
            im = im.resize((w, h), Image.NEAREST)
        canvas.paste(im, (x, y + 16))
        draw.text((x + 2, y + 1), lab[:42], fill=(255, 240, 120))
    return canvas


def inspect_episode(g, ep_name):
    setup = g["setup"]
    goal = _dec(setup["task_goal"][()])
    diff = _dec(setup["difficulty"][()])
    seed = int(setup["seed"][()])
    K_front = np.asarray(setup["front_camera_intrinsic"][()], dtype=np.float64)
    ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    N = len(ts_keys)

    is_demo = np.array([bool(g[k]["info"]["is_video_demo"][()]) for k in ts_keys])
    n_demo = int(is_demo.sum())
    n_exec = N - n_demo
    eefs = np.array([g[k]["obs"]["eef_state"][()] for k in ts_keys], dtype=np.float64)
    grips = np.array([g[k]["obs"]["gripper_state"][()] for k in ts_keys], dtype=np.float64)
    sgs = [_dec(g[k]["info"]["simple_subgoal"][()]) for k in ts_keys]

    print(f"\n{'=' * 80}")
    print(f"{ep_name} | diff={diff} | seed={seed} | demo={n_demo} | exec={n_exec}")
    print(f"Goal: {goal}")
    print(f"{'=' * 80}")

    for label, t in [("demo_t0", 0), ("demo_mid_wait", max(0, n_demo - 80)), ("exec_t0", n_demo)]:
        tg = g[ts_keys[t]]
        fr_f = pg.frame_from_h5(tg, "front", t)
        fr_w = pg.frame_from_h5(tg, "wrist", t)
        rgb = fr_f.rgb
        print(f"\n  [{label} t={t}] front_rgb mean={rgb.mean(axis=(0,1)).round(1).tolist()} "
              f"std={rgb.std(axis=(0,1)).round(1).tolist()}")
        for h_min in (0.006, 0.003, 0.002):
            for wb in (False, True):
                if h_min != 0.006 and wb:
                    continue
                sc = pg.detect(fr_f, h_min=h_min, white_balance=wb)
                print(f"    plus_geo(h_min={h_min:.3f}, wb={wb}): {len(sc.objects)} objs, {len(sc.dropped)} dropped")
                for ob in sc.objects:
                    print(f"      id={ob.id:2d} xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top*100:4.1f}cm "
                          f"area={ob.area*1e4:5.1f}cm2 {ob.length*100:.1f}x{ob.width*100:.1f}cm "
                          f"kind={ob.kind} shape={ob.shape} col={ob.colour.get('name')} rgb={ob.colour.get('rgb')}")
        if label == "exec_t0":
            sc_w = pg.detect(fr_w, h_min=0.006, white_balance=True)
            print(f"    wrist plus_geo(h_min=0.006, wb=True): {len(sc_w.objects)} objs")
            for ob in sc_w.objects:
                print(f"      W id={ob.id:2d} xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top*100:4.1f}cm "
                      f"area={ob.area*1e4:5.1f}cm2 col={ob.colour.get('name')} rgb={ob.colour.get('rgb')}")

    demo_ev = gripper_events(grips[:n_demo, 0], closed=0.032, min_len=3)
    print(f"\n  Demo gripper events ({len(demo_ev)}):")
    for t, kind in demo_ev:
        win = slice(max(0, t - 15), min(n_demo, t + 20))
        z_min_idx = win.start + int(np.argmin(eefs[win, 2]))
        print(f"    t={t:4d} {kind:7s} eef@t=({eefs[t,0]:+.3f},{eefs[t,1]:+.3f},{eefs[t,2]:+.3f}) "
              f"eef@zmin({z_min_idx})=({eefs[z_min_idx,0]:+.3f},{eefs[z_min_idx,1]:+.3f},{eefs[z_min_idx,2]:+.3f}) "
              f"grip={grips[t,0]:.4f} sg={sgs[t]!r}")

    fr0 = pg.frame_from_h5(g[ts_keys[0]], "front", 0)
    pts0 = _world_xyz_map(fr0, K_front)
    fr_ex = pg.frame_from_h5(g[ts_keys[n_demo]], "front", n_demo)
    pts_ex = _world_xyz_map(fr_ex, K_front)
    table_mask = (pts0[..., 2] > -0.015) & (pts0[..., 2] < 0.015) & (pts0[..., 0] > -0.40) & (pts0[..., 0] < 0.35) & (np.abs(pts0[..., 1]) < 0.42)
    diff_0_ex = np.abs(fr_ex.rgb.astype(np.int16) - fr0.rgb.astype(np.int16)).mean(axis=-1)
    changed_px = (diff_0_ex > 15) & table_mask
    print(f"\n  Table pixels changed between t=0 and exec_t0: {int(changed_px.sum())} / {int(table_mask.sum())}")

    print("\n  Height & RGB profile at drop positions (at t=0 and at exec_t0):")
    drop_xys = []
    for t, kind in demo_ev:
        if kind == "release":
            win = slice(max(0, t - 10), min(n_demo, t + 10))
            z_min_idx = win.start + int(np.argmin(eefs[win, 2]))
            drop_xys.append((t, eefs[z_min_idx, :2].copy(), sgs[t]))
    for idx_d, (td, xy, sg) in enumerate(drop_xys):
        d0 = np.linalg.norm(pts0[..., :2] - xy, axis=-1)
        m_in = d0 < 0.035
        m_ring = (d0 >= 0.045) & (d0 < 0.065)
        z_in_0 = pts0[m_in, 2]
        z_ring_0 = pts0[m_ring, 2]
        d_ex = np.linalg.norm(pts_ex[..., :2] - xy, axis=-1)
        z_in_ex = pts_ex[d_ex < 0.035, 2]
        rgb_in_0 = fr0.rgb[m_in]
        rgb_in_ex = fr_ex.rgb[d_ex < 0.035]
        print(f"    drop#{idx_d+1:2d} t={td:4d} xy=({xy[0]:+.3f},{xy[1]:+.3f}) sg={sg!r}: "
              f"t0_z_med={np.median(z_in_0)*1000:5.1f}mm(ring={np.median(z_ring_0)*1000:4.1f}mm) "
              f"t0_rgb_med={np.median(rgb_in_0,axis=0).astype(int).tolist()} "
              f"ex_z_med={np.median(z_in_ex)*1000:5.1f}mm ex_rgb_med={np.median(rgb_in_ex,axis=0).astype(int).tolist()}")

    print(f"\n  Execution phase detailed kinematics (t={n_demo}..{N-1}, {n_exec} steps):")
    ex_eef = eefs[n_demo:]
    ex_grip = grips[n_demo:]
    ex_sg = sgs[n_demo:]
    ex_ev = gripper_events(ex_grip[:, 0], closed=0.032, min_len=2)
    print(f"    Exec gripper events (relative to exec start): {ex_ev}")
    key_rel = set(range(0, n_exec, 15))
    key_rel.add(n_exec - 1)
    for t_rel, _ in ex_ev:
        for dt in range(-8, 15, 2):
            if 0 <= t_rel + dt < n_exec:
                key_rel.add(t_rel + dt)
    for t_rel in range(max(0, n_exec - 35), n_exec, 3):
        key_rel.add(t_rel)
    for t_rel in sorted(key_rel):
        t_abs = n_demo + t_rel
        p = ex_eef[t_rel]
        g_w = ex_grip[t_rel, 0]
        cmd_g = float(g[ts_keys[t_abs]]["action"]["joint_action"][()][-1])
        print(f"    ex+{t_rel:3d} eef=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) rpy=({p[3]:+.2f},{p[4]:+.2f},{p[5]:+.2f}) "
              f"finger={g_w:.4f} cmd_g={cmd_g:+.1f} sg={ex_sg[t_rel]!r}")

    frames_sheet = []
    frames_sheet.append((Image.fromarray(fr0.rgb), "t=0 demo_start"))
    for idx_e, (t, kind) in enumerate(demo_ev):
        fr = pg.frame_from_h5(g[ts_keys[t]], "front", t)
        frames_sheet.append((Image.fromarray(fr.rgb), f"t={t} {kind} ({sgs[t][:18]})"))
    swap_start = max(0, n_demo - 180)
    for t in range(swap_start, n_demo, 18):
        fr = pg.frame_from_h5(g[ts_keys[t]], "front", t)
        frames_sheet.append((Image.fromarray(fr.rgb), f"t={t} tail/{sgs[t][:16]}"))
    frames_sheet.append((Image.fromarray(fr_ex.rgb), f"t={n_demo} EXEC_START"))
    _make_grid(frames_sheet, cols=5, scale=1).save(OUT_DIR / f"{ep_name}_demo_sheet.png")

    ex_frames = []
    ex_idxs = sorted(set(list(range(0, n_exec, 12)) + list(range(max(0, n_exec - 12), n_exec, 3)) + [n_exec - 1]))
    for t_rel in ex_idxs:
        t_abs = n_demo + t_rel
        ff = pg.frame_from_h5(g[ts_keys[t_abs]], "front", t_abs).rgb
        fw = pg.frame_from_h5(g[ts_keys[t_abs]], "wrist", t_abs).rgb
        comb = np.concatenate([ff, fw], axis=1)
        ex_frames.append((Image.fromarray(comb), f"ex+{t_rel} z={ex_eef[t_rel,2]:.3f} f={ex_grip[t_rel,0]:.3f}"))
    _make_grid(ex_frames, cols=3, scale=1).save(OUT_DIR / f"{ep_name}_exec_sheet.png")

    swap_ts = [i for i in range(n_demo) if "swap" in sgs[i].lower() or "static" in sgs[i].lower()]
    if swap_ts:
        s0, s1 = max(0, swap_ts[0] - 10), min(n_demo - 1, swap_ts[-1] + 10)
    else:
        s0, s1 = max(0, n_demo - 160), n_demo - 1
    swap_imgs = []
    for t in np.linspace(s0, s1, 16, dtype=int):
        fr = pg.frame_from_h5(g[ts_keys[int(t)]], "front", int(t))
        swap_imgs.append((Image.fromarray(fr.rgb), f"t={int(t)} {sgs[int(t)][:20]}"))
    _make_grid(swap_imgs, cols=4, scale=1).save(OUT_DIR / f"{ep_name}_swap_sheet.png")

    sc0 = pg.detect(fr0, h_min=0.006, white_balance=True)
    sc_ex = pg.detect(fr_ex, h_min=0.006, white_balance=True)
    pg.draw_candidates(fr0.rgb, sc0.objects).save(OUT_DIR / f"{ep_name}_t0_geo.png")
    pg.draw_candidates(fr_ex.rgb, sc_ex.objects).save(OUT_DIR / f"{ep_name}_exec0_geo.png")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(H5_PATH, "r") as f:
        for ep_name in sorted(f.keys()):
            inspect_episode(f[ep_name], ep_name)


if __name__ == "__main__":
    main()
