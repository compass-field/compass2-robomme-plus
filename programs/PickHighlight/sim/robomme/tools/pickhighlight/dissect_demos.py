#!/usr/bin/env python3
"""Deep quantitative and visual dissection of PickHighlight Plus H5 demos."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/ph/demos/h5/record_dataset_PickHighlight.h5")
OUT_DIR = Path("<DEV_ROOT>/ph/work/ana/dissect")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def dec(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.dtype.kind in ("S", "O", "U"):
        return [dec(x) for x in v.flat]
    return v


def col_str(c):
    if isinstance(c, dict):
        return str(c.get("name", c))
    return str(c)


def make_sheet(images, labels, cols=5, tile=256):
    if not images:
        return Image.new("RGB", (tile, tile))
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, (im, lbl) in enumerate(zip(images, labels)):
        r, c = divmod(idx, cols)
        pil = Image.fromarray(im).resize((tile, tile)) if isinstance(im, np.ndarray) else im.resize((tile, tile))
        sheet.paste(pil, (c * tile, r * tile))
        draw.rectangle([c * tile, r * tile, c * tile + tile, r * tile + 18], fill=(0, 0, 0))
        draw.text((c * tile + 4, r * tile + 3), str(lbl), fill=(255, 255, 0))
    return sheet


def analyze_episode(f, ep_name):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    meta = json.loads(dec(g["setup/episode_metadata"][()]))
    goal = dec(g["setup/task_goal"][()])
    diff = meta.get("difficulty")
    seed = meta.get("seed")
    print(f"\n==================== {ep_name} (n={n}, diff={diff}, seed={seed}) ====================")
    print(f"Goal: {goal}")
    print(f"Meta: {meta}")

    subgoals = []
    video_demo_count = 0
    prev_simple = None
    eefs = np.zeros((n, 6), dtype=float)
    grips = np.zeros((n, 2), dtype=float)
    grip_cmd = np.zeros(n, dtype=float)
    front_rgbs = []
    wrist_rgbs = []

    for i, k in enumerate(ts):
        tg = g[k]
        info = tg["info"]
        is_vd = bool(info["is_video_demo"][()])
        if is_vd:
            video_demo_count += 1
        sg = dec(info["grounded_subgoal"][()])
        sg_simple = dec(info["simple_subgoal"][()])
        ns = int(info["native_control_step"][()])
        eefs[i] = np.asarray(tg["obs/eef_state"][()], dtype=float).reshape(-1)[:6]
        grips[i] = np.asarray(tg["obs/gripper_state"][()], dtype=float).reshape(-1)[:2]
        ja = np.asarray(tg["action/joint_action"][()], dtype=float).reshape(-1)
        grip_cmd[i] = ja[7] if len(ja) > 7 else 0.0
        if sg_simple != prev_simple:
            subgoals.append((i, ns, is_vd, sg_simple, sg))
            prev_simple = sg_simple
        front_rgbs.append(np.asarray(tg["obs/front_rgb"][()], dtype=np.uint8))
        wrist_rgbs.append(np.asarray(tg["obs/wrist_rgb"][()], dtype=np.uint8))

    print(f"is_video_demo frames: {video_demo_count}")
    print(f"Major subgoal phases ({len(subgoals)}):")
    for idx, (t_start, ns, vd, sgs, sgg) in enumerate(subgoals):
        t_end = subgoals[idx + 1][0] if idx + 1 < len(subgoals) else n
        seg_eef = eefs[t_start:t_end]
        seg_g = grips[t_start:t_end].mean(axis=1)
        min_z_idx = int(np.argmin(seg_eef[:, 2]))
        max_z_idx = int(np.argmax(seg_eef[:, 2]))
        print(
            f"  [{t_start:4d}..{t_end:4d}] ({t_end-t_start:3d} st) {sgg:45s} | "
            f"min_z={seg_eef[min_z_idx,2]:.3f}@{t_start+min_z_idx:4d} xy=({seg_eef[min_z_idx,0]:+.3f},{seg_eef[min_z_idx,1]:+.3f}) "
            f"max_z={seg_eef[max_z_idx,2]:.3f}@{t_start+max_z_idx:4d} | "
            f"f=[{seg_g.min():.4f}..{seg_g.max():.4f}]"
        )

    # Detect highlight appearance/disappearance precisely on t=0..160 using pixel brightness delta vs t=0
    rgbs_f = np.stack(front_rgbs, axis=0).astype(np.float32)
    delta0 = rgbs_f[:min(n, 200)] - rgbs_f[0:1]
    brighten_mask = (delta0[:, 20:, :, 0] > 35) & (delta0[:, 20:, :, 1] > 35) & (delta0[:, 20:, :, 2] > 35)
    brighten_cnt = brighten_mask.sum(axis=(1, 2))
    # Also check per-frame diff to detect exact on/off frames of highlight
    step_bright = ((rgbs_f[1:min(n, 160), 20:, :, :] - rgbs_f[:min(n, 160)-1, 20:, :, :]) > 30).all(axis=-1).sum(axis=(1, 2))
    step_dark = ((rgbs_f[:min(n, 160)-1, 20:, :, :] - rgbs_f[1:min(n, 160), 20:, :, :]) > 30).all(axis=-1).sum(axis=(1, 2))
    on_ts = np.where(step_bright > 60)[0] + 1
    off_ts = np.where(step_dark > 60)[0] + 1
    print(f"Highlight/large RGB step-ON (>60px) frames in 0..160: {on_ts.tolist()}")
    print(f"Highlight/large RGB step-OFF (>60px) frames in 0..160: {off_ts.tolist()}")
    print("Bright-delta (>35 all ch vs t0) summary t=0..80:")
    print("  " + " ".join(f"{t}:{int(brighten_cnt[t])}" for t in range(0, min(n, 81), 1) if brighten_cnt[t] > 30 or t in (0, 9, 10, 50, 54, 55, 60, 70, 80)))

    # Run plus_geo on t=0 and compare objects over time (every 20 frames) to detect object motion/rearrangements!
    fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
    sc0 = pg.detect(fr0)
    print(f"\nplus_geo at t=0: n_obj={len(sc0.objects)} warn={sc0.warnings} ")
    for o in sc0.objects:
        x0, y0, x1, y1 = o.bbox
        patch = front_rgbs[0][max(0, y0):min(256, y1), max(0, x0):min(256, x1)]
        mrgb = patch.mean(axis=(0, 1)).astype(int).tolist() if patch.size else [0, 0, 0]
        print(
            f"  id={o.id:2d} kind={o.kind:6s} col={col_str(o.colour):8s} rgb={str(mrgb):15s} "
            f"xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} area={o.area:.5f} "
            f"lw=({o.length:.3f},{o.width:.3f}) sh={o.shape:6s} bbox={o.bbox}"
        )

    # Check wrist view at t=0 too
    fr0w = pg.frame_from_h5(g["timestep_0"], "wrist", 0)
    sc0w = pg.detect(fr0w)
    print(f"plus_geo WRIST at t=0: n_obj={len(sc0w.objects)} warn={sc0w.warnings}")

    # Track object motion across the episode (sample every 10 frames + subgoal boundaries)
    print(f"\nScene motion / rearrangement probe ({ep_name}):")
    prev_xys = np.array([o.xy for o in sc0.objects]) if sc0.objects else np.zeros((0, 2))
    sample_ts = sorted(set(list(range(0, n, 15)) + [s[0] for s in subgoals] + [n - 1]))
    motion_events = []
    for t in sample_ts:
        fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        sc = pg.detect(fr)
        cur_xys = np.array([o.xy for o in sc.objects]) if sc.objects else np.zeros((0, 2))
        if len(prev_xys) and len(cur_xys):
            # Nearest neighbor shift for each object
            dists = np.linalg.norm(cur_xys[:, None, :] - prev_xys[None, :, :], axis=-1)
            min_d = dists.min(axis=1)
            moved = np.where(min_d > 0.015)[0]
            if len(moved):
                # Exclude object right under gripper
                ee_xy = eefs[t, :2]
                non_ee = [int(m) for m in moved if np.linalg.norm(cur_xys[m] - ee_xy) > 0.06]
                if non_ee:
                    motion_events.append((t, len(sc.objects), len(non_ee), [round(float(min_d[m]), 3) for m in non_ee]))
        prev_xys = cur_xys
    print(f"Non-gripper object shifts (>1.5cm between sampled frames, {len(motion_events)} events, first 25):")
    for ev in motion_events[:25]:
        print(f"  t={ev[0]:4d}: n_obj={ev[1]:2d}, shifted_non_ee={ev[2]}, shifts={ev[3]}")

    # Check pairwise minimum clearance at t=0
    if len(sc0.objects) >= 2:
        pts = np.array([o.xy for o in sc0.objects])
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 99.0)
        print(f"Min center-to-center distance at t=0: {dmat.min():.4f} m (sorted 5 smallest: {np.sort(dmat[np.triu_indices(len(pts), 1)])[:5].round(4).tolist()})")

    # Save visual artifacts
    early_ts = [t for t in range(0, min(n, 120), 4)]
    make_sheet(
        [front_rgbs[t] for t in early_ts[:30]],
        [f"t={t} b+={int(brighten_cnt[t]) if t < len(brighten_cnt) else 0}" for t in early_ts[:30]],
        cols=5, tile=256
    ).save(OUT_DIR / f"{ep_name}_early.png")

    peak_t = int(np.argmax(brighten_cnt[:min(len(brighten_cnt), 100)]))
    diff_vis = np.clip((rgbs_f[peak_t] - rgbs_f[0]) * 2.5 + 128, 0, 255).astype(np.uint8)
    ov0 = np.asarray(pg.draw_candidates(front_rgbs[0], sc0.objects))
    ov_pk = np.asarray(pg.draw_candidates(front_rgbs[peak_t], sc0.objects))
    make_sheet(
        [front_rgbs[0], front_rgbs[peak_t], diff_vis, ov0, ov_pk],
        ["t=0", f"peak_hl t={peak_t}", f"diff(t={peak_t}-t0)", "plus_geo t=0", f"plus_geo on t={peak_t}"],
        cols=5, tile=256
    ).save(OUT_DIR / f"{ep_name}_highlight.png")

    sg_imgs = [front_rgbs[s[0]] for s in subgoals]
    sg_lbls = [f"t={s[0]} {s[3][:26]}" for s in subgoals]
    make_sheet(sg_imgs[:25], sg_lbls[:25], cols=5, tile=256).save(OUT_DIR / f"{ep_name}_subgoals.png")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_episode(f, ep)


if __name__ == "__main__":
    main()
