#!/usr/bin/env python3
"""Deep quantitative and visual dissection of PickXtimes Plus H5 demos."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

CODE = Path("<DEV_ROOT>/px/code/sim/robomme")
sys.path.insert(0, str(CODE))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/px/demos/h5/record_dataset_PickXtimes.h5")
OUT = Path("<DEV_ROOT>/px/work/ana")
OUT.mkdir(parents=True, exist_ok=True)


def decode_str(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.size > 0:
        x = v.ravel()[0]
        return x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
    return str(v)


def make_sheet(images, labels, cols=5, pad=4):
    if not images:
        return None
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + 18 + pad) + pad), (25, 25, 25))
    draw = ImageDraw.Draw(canvas)
    for idx, (img, lab) in enumerate(zip(images, labels)):
        r, c = divmod(idx, cols)
        x0 = pad + c * (w + pad)
        y0 = pad + r * (h + 18 + pad)
        canvas.paste(Image.fromarray(img), (x0, y0))
        draw.text((x0 + 2, y0 + h + 2), lab[:36], fill=(240, 240, 240))
    return canvas


def analyze_episode(ep_key, g):
    meta = json.loads(decode_str(g["setup/episode_metadata"][()]))
    goal = decode_str(g["setup/task_goal"][()])
    K_front = np.array(g["setup/front_camera_intrinsic"][()], dtype=float)
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    T = len(ts)

    eef = np.zeros((T, 6))
    grip = np.zeros((T, 2))
    q = np.zeros((T, 7))
    act_g = np.zeros(T)
    subgoals = []
    grounded = []
    ext0 = None

    for i, tk in enumerate(ts):
        tg = g[tk]
        eef[i] = np.array(tg["obs/eef_state"][()], dtype=float).ravel()[:6]
        grip[i] = np.array(tg["obs/gripper_state"][()], dtype=float).ravel()[:2]
        q[i] = np.array(tg["obs/joint_state"][()], dtype=float).ravel()[:7]
        act_g[i] = float(np.array(tg["action/joint_action"][()], dtype=float).ravel()[-1])
        subgoals.append(decode_str(tg["info/simple_subgoal"][()]))
        grounded.append(decode_str(tg["info/grounded_subgoal"][()]))
        if i == 0:
            ext0 = np.array(tg["obs/front_camera_extrinsic"][()], dtype=float)

    diff = meta.get("difficulty")
    seed = meta.get("seed")
    var = meta.get("perceptual_variation")
    print(f"\n==================== {ep_key} ({diff}) ====================")
    print(f"seed={seed} T={T} variation={var}")
    print(f"goal: {goal}")
    print(f"front_K:\n{K_front}\nfront_ext[0]:\n{np.round(ext0, 4)}")

    segs = []
    start = 0
    for i in range(1, T):
        if subgoals[i] != subgoals[i - 1]:
            segs.append((start, i - 1, subgoals[i - 1], grounded[start], grounded[i - 1]))
            start = i
    segs.append((start, T - 1, subgoals[T - 1], grounded[start], grounded[T - 1]))

    print(f"Subgoal segments ({len(segs)}):")
    for idx, (s0, s1, sg, g0, g1) in enumerate(segs):
        z_seg = eef[s0:s1 + 1, 2]
        f_seg = grip[s0:s1 + 1].mean(axis=1)
        xy1 = eef[s1, :2]
        min_z_t = s0 + int(np.argmin(z_seg))
        max_z_t = s0 + int(np.argmax(z_seg))
        print(
            f"  [{idx:02d}] {s0:4d}..{s1:4d} (len={s1-s0+1:3d}) | {sg:42s} | "
            f"z:[min={z_seg.min():.3f}@{min_z_t}, max={z_seg.max():.3f}@{max_z_t}, end={eef[s1,2]:.3f}] "
            f"f:[min={f_seg.min():.4f}, end={f_seg[-1]:.4f}] "
            f"xy_minz={np.round(eef[min_z_t,:2],3)} xy_end={np.round(xy1,3)}"
        )
        if g0 != g1:
            print(f"       grounded changed: {g0}  -->  {g1}")
        else:
            print(f"       grounded: {g0}")

    print("\n  Detailed transition kinematics:")
    for idx, (s0, s1, sg, _, _) in enumerate(segs):
        if "place" in sg:
            opens = [t for t in range(s0, s1 + 1) if act_g[t] > 0]
            t_open = opens[0] if opens else -1
            if t_open >= 0:
                print(
                    f"    PLACE [{idx:02d}] {s0}..{s1}: open_cmd@{t_open} "
                    f"(eef={np.round(eef[t_open,:3],3)}, finger={grip[t_open].mean():.4f}), "
                    f"end@{s1} (eef={np.round(eef[s1,:3],3)}, finger={grip[s1].mean():.4f}, "
                    f"dz_after_open={eef[s1,2]-eef[t_open,2]:.3f}, dt_after_open={s1-t_open})"
                )
        elif "pick" in sg:
            closes = [t for t in range(s0, s1 + 1) if act_g[t] < 0]
            t_close = closes[0] if closes else -1
            if t_close >= 0:
                print(
                    f"    PICK  [{idx:02d}] {s0}..{s1}: close_cmd@{t_close} "
                    f"(eef={np.round(eef[t_close,:3],3)}, finger={grip[t_close].mean():.4f}), "
                    f"end@{s1} (eef={np.round(eef[s1,:3],3)}, finger={grip[s1].mean():.4f}, "
                    f"dz_after_close={eef[s1,2]-eef[t_close,2]:.3f}, dt_after_close={s1-t_close})"
                )
        elif "button" in sg:
            z_seg = eef[s0:s1 + 1, 2]
            t_minz = s0 + int(np.argmin(z_seg))
            print(
                f"    BTN   [{idx:02d}] {s0}..{s1}: min_z@{t_minz} "
                f"(eef={np.round(eef[t_minz,:3],3)}, finger={grip[t_minz].mean():.4f}, act_g={act_g[t_minz]:.1f}), "
                f"end@{s1} (eef={np.round(eef[s1,:3],3)}, finger={grip[s1].mean():.4f})"
            )

    print("\n  plus_geo detection on t=0 (front + wrist):")
    fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
    wr0 = pg.frame_from_h5(g["timestep_0"], "wrist", 0)
    sc_f = pg.detect(fr0)
    sc_w = pg.detect(wr0)
    sc_b = pg.detect_views([fr0, wr0])
    print(f"    front table_z={sc_f.plane} warnings={sc_f.warnings} n_obj={len(sc_f.objects)}")
    for ob in sc_f.objects:
        cname = ob.colour.get("name")
        crgb = ob.colour.get("rgb")
        csat = ob.colour.get("sat", 0)
        print(f"      F#{ob.id}: xy={np.round(ob.xy,3)} top={ob.top:.4f} area={ob.area*1e4:.1f}cm2 L={ob.length:.3f} W={ob.width:.3f} shape={ob.shape} kind={ob.kind} col={cname} rgb={crgb} sat={csat:.2f}")
    print(f"    wrist table_z={sc_w.plane} warnings={sc_w.warnings} n_obj={len(sc_w.objects)}")
    for ob in sc_w.objects:
        cname = ob.colour.get("name")
        print(f"      W#{ob.id}: xy={np.round(ob.xy,3)} top={ob.top:.4f} area={ob.area*1e4:.1f}cm2 L={ob.length:.3f} W={ob.width:.3f} shape={ob.shape} kind={ob.kind} col={cname}")
    print(f"    merged n_obj={len(sc_b.objects)}")

    sample_idx = sorted(set([0] + [s0 for s0, *_ in segs] + [min(T - 1, (s0 + s1) // 2) for s0, s1, *_ in segs] + [T - 1]))
    if len(sample_idx) > 25:
        pick_i = np.linspace(0, len(sample_idx) - 1, 25).astype(int)
        sample_idx = [sample_idx[i] for i in pick_i]
    imgs_f, imgs_w, labs = [], [], []
    for t in sample_idx:
        tk = ts[t]
        frgb = np.array(g[tk]["obs/front_rgb"][()], dtype=np.uint8)
        wrgb = np.array(g[tk]["obs/wrist_rgb"][()], dtype=np.uint8)
        imgs_f.append(frgb)
        imgs_w.append(wrgb)
        short_sg = subgoals[t].replace("pick up the ", "P:").replace("place the ", "PL:").replace(" cube", "").replace(" onto the target", "->T").replace(" for the ", " #").replace(" time", "").replace("press the button to stop", "BTN")
        labs.append(f"t={t} {short_sg}")
    sh_f = make_sheet(imgs_f, labs, cols=5)
    sh_w = make_sheet(imgs_w, labs, cols=5)
    sh_f.save(OUT / f"{ep_key}_front_sheet.jpg", quality=90)
    sh_w.save(OUT / f"{ep_key}_wrist_sheet.jpg", quality=90)

    ov = np.array(pg.draw_candidates(fr0.rgb, sc_f.objects).resize((256, 256)))
    side = np.concatenate([fr0.rgb, ov, wr0.rgb], axis=1)
    Image.fromarray(side).save(OUT / f"{ep_key}_t0_geo.png")


with h5py.File(H5_PATH, "r") as f:
    for epk in sorted(f.keys()):
        analyze_episode(epk, f[epk])
print("\nSaved visual sheets to", OUT)
