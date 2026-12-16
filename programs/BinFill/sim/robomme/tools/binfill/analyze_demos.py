"""Deep quantitative and visual dissection of released Plus H5 demos for BinFill."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "<DEV_ROOT>/bf/code/sim/robomme")
from tasks import plus_geo as pg


def render_contact_sheet(frames_rgb, labels, cols=6, scale=1, out_path=None):
    if not frames_rgb:
        return
    h, w = frames_rgb[0].shape[:2]
    tw, th = w * scale, h * scale
    rows = (len(frames_rgb) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + 18)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (rgb, lbl) in enumerate(zip(frames_rgb, labels)):
        r, c = divmod(idx, cols)
        im = Image.fromarray(rgb)
        if scale != 1:
            im = im.resize((tw, th), Image.NEAREST)
        canvas.paste(im, (c * tw, r * (th + 18) + 18))
        draw.text((c * tw + 4, r * (th + 18) + 2), lbl, fill=(255, 255, 100))
    if out_path:
        canvas.save(out_path)
    return canvas


def main():
    h5_path = Path("<DEV_ROOT>/bf/demos/h5/record_dataset_BinFill.h5")
    out_dir = Path("<DEV_ROOT>/bf/work/ana/demos")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    with h5py.File(h5_path, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            n = len(ts)
            goal = g["setup/task_goal"][()]
            if isinstance(goal, np.ndarray):
                goal = goal.ravel()[0]
            if isinstance(goal, bytes):
                goal = goal.decode()
            diff = g["setup/difficulty"][()]
            if isinstance(diff, bytes):
                diff = diff.decode()
            meta = json.loads(g["setup/episode_metadata"][()].decode() if isinstance(g["setup/episode_metadata"][()], bytes) else str(g["setup/episode_metadata"][()]))

            # Sample 30 evenly spaced frames + every subgoal boundary
            subgoals = []
            eefs = []
            grips = []
            joints = []
            for i, k in enumerate(ts):
                sg = g[k]["info/simple_subgoal"][()]
                if isinstance(sg, bytes):
                    sg = sg.decode()
                subgoals.append(sg)
                eefs.append(np.asarray(g[k]["obs/eef_state"][()], dtype=float))
                grips.append(np.asarray(g[k]["obs/gripper_state"][()], dtype=float))
                joints.append(np.asarray(g[k]["obs/joint_state"][()], dtype=float))
            eefs = np.array(eefs)
            grips = np.array(grips)
            joints = np.array(joints)

            # Evenly spaced front+wrist contact sheet (24 frames)
            sample_idx = np.linspace(0, n - 1, 24, dtype=int)
            front_imgs = [np.asarray(g[ts[i]]["obs/front_rgb"][()]) for i in sample_idx]
            wrist_imgs = [np.asarray(g[ts[i]]["obs/wrist_rgb"][()]) for i in sample_idx]
            labels = [f"t={i} {subgoals[i][:24]}" for i in sample_idx]
            render_contact_sheet(front_imgs, labels, cols=6, out_path=out_dir / f"{ep}_front_overview.png")
            render_contact_sheet(wrist_imgs, labels, cols=6, out_path=out_dir / f"{ep}_wrist_overview.png")

            # Also render key transition frames (first 100 steps every 10, plus around each subgoal transition)
            trans_idx = []
            for i in range(n):
                if i == 0 or subgoals[i] != subgoals[i - 1]:
                    for d in (-5, 0, 5):
                        j = max(0, min(n - 1, i + d))
                        if j not in trans_idx:
                            trans_idx.append(j)
            trans_idx = sorted(set(trans_idx))
            # take up to 36 transitions (just 0 offset and -5/+10)
            b_idx = [0] + [i for i in range(1, n) if subgoals[i] != subgoals[i - 1]] + [n - 1]
            b_imgs = []
            b_lbls = []
            for i in b_idx:
                fr = np.asarray(g[ts[i]]["obs/front_rgb"][()])
                wr = np.asarray(g[ts[i]]["obs/wrist_rgb"][()])
                pair = np.concatenate([fr, wr], axis=1)
                b_imgs.append(pair)
                b_lbls.append(f"t={i} z={eefs[i,2]:.3f} g={grips[i,0]:.3f} {subgoals[i][:28]}")
            render_contact_sheet(b_imgs, b_lbls, cols=3, out_path=out_dir / f"{ep}_transitions.png")

            # Analyze plus_geo on t=0 and every 50 steps
            print(f"\n================ {ep} ({diff}) goal={goal} ================")
            print(f"n_steps={n}, meta={meta}")
            print(f"Front RGB mean/std at t=0: {front_imgs[0].mean(axis=(0,1)).round(1)} / {front_imgs[0].std(axis=(0,1)).round(1)}")
            # Print gripper events (grasp/release)
            w = grips[:, 0]
            closed = w < 0.030
            grasp_steps = [i for i in range(1, n) if closed[i] and not closed[i-1]]
            rel_steps = [i for i in range(1, n) if (not closed[i]) and closed[i-1]]
            print(f"Gripper close events (w<0.030): {[(i, np.round(eefs[i,:3], 3).tolist(), round(w[i],4)) for i in grasp_steps]}")
            print(f"Gripper open  events (w>=0.030): {[(i, np.round(eefs[i,:3], 3).tolist(), round(w[i],4)) for i in rel_steps]}")
            # Button press: look at last subgoal trajectory
            last_start = b_idx[-2]
            seg_eef = eefs[last_start:]
            min_z_idx = last_start + int(np.argmin(seg_eef[:, 2]))
            print(f"Last subgoal ({subgoals[last_start]}): t={last_start}..{n-1}, min_z={eefs[min_z_idx,2]:.4f} at t={min_z_idx}, xy={eefs[min_z_idx,:2].round(4).tolist()}, grip={w[min_z_idx]:.4f}")

            # Run plus_geo on t=0, 50, 100, 200, 300, ...
            geo_reports = []
            for t in sorted(set([0, 25, 50, 100, 150, 200, 300, 400, 500, n - 1])):
                if t >= n:
                    continue
                fr_f = pg.frame_from_h5(g[ts[t]], "front", t)
                sc_f = pg.detect(fr_f)
                sc_wb = pg.detect(fr_f, white_balance=True)
                objs_info = [(o.id, o.kind, o.shape, o.colour["name"], round(o.top, 4), round(o.area*1e4, 1), [round(float(x), 3) for x in o.xy]) for o in sc_f.objects]
                wb_colors = [o.colour["name"] for o in sc_wb.objects]
                drop_info = [(o.kind, o.shape, round(o.top, 4), round(o.area*1e4, 1), [round(float(x), 3) for x in o.xy]) for o in sc_f.dropped]
                print(f"  geo t={t:4d}: n_obj={len(sc_f.objects)} (plane={sc_f.plane[2]:.4f} warn={sc_f.warnings})")
                if t in (0, 100, 200, n-1):
                    for oi, wbc in zip(objs_info, wb_colors):
                        print(f"    obj id={oi[0]:2d} kind={oi[1]:6s} shape={oi[2]:8s} col={oi[3]:7s}(wb:{wbc:7s}) top={oi[4]:.4f} area={oi[5]:5.1f}cm2 xy={oi[6]}")
                    for di in drop_info:
                        print(f"    DROP kind={di[0]:8s} shape={di[1]:8s} top={di[2]:.4f} area={di[3]:5.1f}cm2 xy={di[4]}")
                geo_reports.append({"t": t, "n_obj": len(sc_f.objects), "objs": objs_info, "wb_colors": wb_colors, "dropped": drop_info})

            # Save annotated plus_geo image at t=0
            fr0 = pg.frame_from_h5(g[ts[0]], "front", 0)
            sc0 = pg.detect(fr0)
            pg.draw_candidates(fr0.rgb, sc0.objects).save(out_dir / f"{ep}_t0_geo.png")

            summary[ep] = {
                "difficulty": diff, "goal": goal, "n_steps": n, "meta": meta,
                "grasp_steps": grasp_steps, "rel_steps": rel_steps,
                "geo_t0": geo_reports[0],
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved contact sheets and summary to", out_dir)

if __name__ == "__main__":
    main()
