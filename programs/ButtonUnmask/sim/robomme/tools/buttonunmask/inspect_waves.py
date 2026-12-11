#!/usr/bin/env python3
"""Inspect exact reveal waves, wrist camera visibility, occluder motion, button press, and pick/putdown kinematics."""
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from tasks import plus_geo as pg


def main():
    h5_path = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_ButtonUnmask.h5")
    out_dir = Path("<WORK_DIR>/ana/demos")
    out_dir.mkdir(parents=True, exist_ok=True)
    f = h5py.File(h5_path, "r")

    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        goal = g["setup/task_goal"][()][0]
        if isinstance(goal, bytes): goal = goal.decode()
        print(f"================ {ep_name} (n={n}) ================")
        print("Goal:", goal)

        # 1. Inspect button press trajectory (t=0..150)
        eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(min(n, 160))])
        grips = np.array([g[f"timestep_{t}/obs/gripper_state"][()] for t in range(min(n, 160))])
        sgs = []
        for t in range(min(n, 160)):
            s = g[f"timestep_{t}/info/simple_subgoal"][()]
            sgs.append(s.decode() if isinstance(s, bytes) else str(s))
        t_press = next((t for t, s in enumerate(sgs) if s != "press the button"), -1)
        t_pick = next((t for t, s in enumerate(sgs) if "pick up" in s), -1)
        print(f"Button press ends at t={t_press} (eef={eefs[t_press][:3].round(3)}, grip={grips[t_press].round(4)}); first pick starts at t={t_pick}")
        print(f"Min z during press (0..{t_press+5}): {eefs[:t_press+5, 2].min():.4f} at t={int(np.argmin(eefs[:t_press+5, 2]))}")

        # 2. Check wrist vs front detections every 5 steps from t=0..145
        print("  t   | front_n (cubes/bins) | wrist_n (cubes/bins) | merged_n | occluder_xy      | eef_xyz")
        for t in range(0, min(n, 155), 5):
            ff = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
            fw = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
            sf = pg.detect(ff)
            sw = pg.detect(fw)
            sm = pg.detect_views([ff, fw])
            fc = sum(1 for o in sf.objects if o.top < 0.05 and o.area < 0.0025)
            fb = sum(1 for o in sf.objects if o.top >= 0.055)
            wc = sum(1 for o in sw.objects if o.top < 0.05 and o.area < 0.0025)
            wb = sum(1 for o in sw.objects if o.top >= 0.055)
            occ = [[round(v, 3) for v in o.xy] for o in sf.dropped if o.kind == "tall"]
            print(f"  {t:3d} | {len(sf.objects):2d} ({fc:2d}c/{fb:2d}b)          | {len(sw.objects):2d} ({wc:2d}c/{wb:2d}b)          | {len(sm.objects):2d}       | {str(occ):16s} | {eefs[t][:3].round(3)}")

        # 3. Print ALL cubes detected in WRIST view at wave peaks!
        print("  --- Detailed cube detections (front vs wrist) at key steps ---")
        for t in [15, 25, 35, 55, 65, 75, 85, 95, 105, 115, 125]:
            if t >= n: continue
            ff = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
            fw = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
            sf = pg.detect(ff)
            sw = pg.detect(fw)
            f_cubes = [(o.colour["name"], [round(v, 3) for v in o.xy], round(o.top*100,1), round(o.area*1e4,1)) for o in sf.objects if 0.02 < o.top < 0.055 and o.area < 0.0028]
            w_cubes = [(o.colour["name"], [round(v, 3) for v in o.xy], round(o.top*100,1), round(o.area*1e4,1)) for o in sw.objects if 0.02 < o.top < 0.055 and o.area < 0.0028]
            if f_cubes or w_cubes:
                print(f"    t={t:3d} FRONT cubes ({len(f_cubes)}): {f_cubes}")
                print(f"    t={t:3d} WRIST cubes ({len(w_cubes)}): {w_cubes}")

        # 4. Make a side-by-side (front | wrist) sheet for t=0..140 every 10 steps (plus t=15,25,55,65,75,85,105,115)
        ts = [0, 10, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145]
        ts = [t for t in ts if t < n]
        cols = 4
        rows = (len(ts) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 512, rows * 256))
        for i, t in enumerate(ts):
            frgb = Image.fromarray(g[f"timestep_{t}/obs/front_rgb"][()])
            wrgb = Image.fromarray(g[f"timestep_{t}/obs/wrist_rgb"][()])
            pair = Image.new("RGB", (512, 256))
            pair.paste(frgb, (0, 0))
            pair.paste(wrgb, (256, 0))
            d = ImageDraw.Draw(pair)
            d.rectangle([0, 0, 140, 18], fill=(0, 0, 0))
            d.text((2, 2), f"t={t} F|W", fill=(255, 255, 0))
            sheet.paste(pair, ((i % cols) * 512, (i // cols) * 256))
        sheet.save(out_dir / f"{ep_name}_fw_waves.jpg", quality=88)

        # 5. Also inspect pick and putdown trajectories (eef z and gripper at subgoal boundaries)
        print("  --- Pick & Putdown kinematics ---")
        prev_s = None
        for t in range(n):
            s = g[f"timestep_{t}/info/simple_subgoal"][()]
            s = s.decode() if isinstance(s, bytes) else str(s)
            if s != prev_s:
                eef = g[f"timestep_{t}/obs/eef_state"][()]
                grip = g[f"timestep_{t}/obs/gripper_state"][()]
                print(f"    t={t:4d} -> {s:52s} eef={eef[:3].round(3)} grip={grip.round(4)}")
                prev_s = s


if __name__ == "__main__":
    main()
