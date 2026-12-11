#!/usr/bin/env python3
"""Measure geometry, trajectories, passes, timings, and expert button-press motion on the 3 Plus StopCube demos."""
import json, sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_StopCube.h5")
OUT_DIR = Path("<WORK_DIR>/ana/demos")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    summary = {}
    with h5py.File(H5_PATH, "r") as f:
        for ep_name in sorted(f.keys()):
            g = f[ep_name]
            n = len([k for k in g.keys() if k.startswith("timestep_")])
            goal = g["setup/task_goal"][0].decode()
            diff = g["setup/difficulty"][()].decode()
            seed = int(g["setup/seed"][()])
            print(f"\n==================== {ep_name} ({diff}, seed={seed}, n={n}) ====================")
            print("Goal:", goal)

            subgoals = []
            eefs, fingers, grips, nsteps, vdemos = [], [], [], [], []
            for t in range(n):
                ts = g[f"timestep_{t}"]
                sg = ts["info/simple_subgoal"][()]
                sg = sg.decode() if isinstance(sg, bytes) else str(sg)
                vdemo = bool(ts["info/is_video_demo"][()])
                nstep = int(ts["info/native_control_step"][()])
                eef = np.array(ts["obs/eef_state"][()], dtype=float)
                fing = np.array(ts["obs/gripper_state"][()], dtype=float)
                act = np.array(ts["action/joint_action"][()], dtype=float)
                eefs.append(eef)
                fingers.append(fing.mean())
                grips.append(act[-1])
                nsteps.append(nstep)
                vdemos.append(vdemo)
                if not subgoals or subgoals[-1][1] != sg:
                    subgoals.append((t, sg))
            eefs = np.array(eefs)
            fingers = np.array(fingers)
            grips = np.array(grips)
            print("is_video_demo count:", sum(vdemos), "native_control_step:", nsteps[0], "..", nsteps[-1])
            print("Subgoal timeline:")
            for t, sg in subgoals:
                print(f"  t={t:3d} (native={nsteps[t]:3d}): eef={np.round(eefs[t,:3],4)} finger={fingers[t]:.3f} grip_cmd={grips[t]:+.1f} | {sg}")

            # Detect objects on every single frame (front camera)
            all_objs = []
            for t in range(n):
                fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
                sc = pg.detect(fr)
                all_objs.append([(o.xy.copy(), float(o.top), float(o.area) * 1e4, o.colour["name"], o.shape, o.length, o.width) for o in sc.objects])

            # Identify button (static, top ~0.025..0.045, area > 30), target (static, top ~0.008..0.022), cube (moving)
            # First print frame 0, 5, 10, 15, 20 to see all objects
            print("Early detections (t=0,5,10,15,20):")
            for t in [0, 5, 10, 15, 20]:
                if t < n:
                    s = "; ".join([f"({xy[0]:+.3f},{xy[1]:+.3f} h={top:.3f} a={area:.1f} {col} {sh})" for xy, top, area, col, sh, _, _ in all_objs[t]])
                    print(f"  t={t:3d}: {s}")

            # Cluster static detections across first 50% of frames to find button and target
            pts_low = []   # top <= 0.022
            pts_btn = []   # top > 0.022 and area > 30
            for t in range(min(n, 150)):
                for xy, top, area, col, sh, L, W in all_objs[t]:
                    if top <= 0.022:
                        pts_low.append((xy[0], xy[1], top, area, col))
                    elif area > 30.0:
                        pts_btn.append((xy[0], xy[1], top, area, col))
            target_xy = np.median([[p[0], p[1]] for p in pts_low], axis=0) if pts_low else None
            target_area = float(np.median([p[3] for p in pts_low])) if pts_low else 0.0
            target_top = float(np.median([p[2] for p in pts_low])) if pts_low else 0.0
            btn_xy = np.median([[p[0], p[1]] for p in pts_btn], axis=0) if pts_btn else None
            btn_area = float(np.median([p[3] for p in pts_btn])) if pts_btn else 0.0
            btn_top = float(np.median([p[2] for p in pts_btn])) if pts_btn else 0.0
            print(f"Estimated button: xy={np.round(btn_xy,4)} top={btn_top:.3f} area={btn_area:.1f}")
            print(f"Estimated target: xy={np.round(target_xy,4)} top={target_top:.3f} area={target_area:.1f} (r~{np.sqrt(target_area/np.pi)/100:.4f}m)")

            # Extract cube trajectory: objects not near button (>0.06m) with top > 0.022
            cube_xy = np.full((n, 2), np.nan)
            cube_top = np.full(n, np.nan)
            cube_area = np.full(n, np.nan)
            for t in range(n):
                cands = []
                for xy, top, area, col, sh, L, W in all_objs[t]:
                    if btn_xy is not None and np.linalg.norm(xy - btn_xy) < 0.06:
                        continue
                    if top > 0.021:
                        cands.append((xy, top, area))
                if len(cands) == 1:
                    cube_xy[t], cube_top[t], cube_area[t] = cands[0]
                elif len(cands) > 1:
                    # pick closest to previous valid
                    prev = cube_xy[t-1] if t > 0 and not np.isnan(cube_xy[t-1,0]) else target_xy
                    cands.sort(key=lambda c: np.linalg.norm(c[0] - prev))
                    cube_xy[t], cube_top[t], cube_area[t] = cands[0]

            # Analyze cube motion and target passes!
            valid = ~np.isnan(cube_xy[:, 0])
            dists = np.linalg.norm(cube_xy - target_xy[None], axis=1)
            speeds = np.full(n, np.nan)
            for t in range(1, n):
                if valid[t] and valid[t-1]:
                    speeds[t] = np.linalg.norm(cube_xy[t] - cube_xy[t-1])

            # Detect local minima of dists (target visits)
            # Also track signed projection along principal axis + perpendicular offset!
            pts_c = cube_xy[valid] - target_xy[None]
            cov = np.cov(pts_c.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, 1]
            minor = eigvecs[:, 0]
            proj_maj = pts_c @ major
            proj_min = pts_c @ minor
            print(f"Cube PCA around target: major_std={np.sqrt(eigvals[1]):.4f}m minor_std={np.sqrt(eigvals[0]):.4f}m "
                  f"maj_range=[{proj_maj.min():+.3f},{proj_maj.max():+.3f}] min_range=[{proj_min.min():+.3f},{proj_min.max():+.3f}]")
            print(f"Cube speed (m/step): median={np.nanmedian(speeds):.4f} max={np.nanmax(speeds):.4f} p90={np.nanpercentile(speeds[valid],90):.4f}")
            print(f"Cube valid frames: {int(valid.sum())}/{n}")

            # Find all target visits (dists < 0.05m local minima, separated by dist > 0.06m or at least 5 steps)
            visits = []
            in_zone = False
            best_t, best_d = -1, 999.0
            for t in range(n):
                d = dists[t]
                if not np.isnan(d) and d < 0.055:
                    if not in_zone:
                        in_zone = True
                        best_t, best_d = t, d
                    elif d < best_d:
                        best_t, best_d = t, d
                else:
                    if in_zone:
                        visits.append((best_t, best_d))
                        in_zone = False
            if in_zone:
                visits.append((best_t, best_d))
            print(f"Detected target visits ({len(visits)}):")
            for i, (vt, vd) in enumerate(visits, 1):
                dt = vt - visits[i-2][0] if i > 1 else vt
                sp = speeds[vt] if not np.isnan(speeds[vt]) else -1
                print(f"  visit #{i:2d}: t={vt:3d} (dt={dt:3d}) dist={vd:.4f}m speed={sp:.4f}m/step xy=({cube_xy[vt,0]:+.3f},{cube_xy[vt,1]:+.3f})")

            # Detect when cube stops! (speed < 0.001 for >= 3 consecutive steps near end)
            stop_t = None
            for t in range(n - 1, 2, -1):
                if valid[t] and valid[t-1] and np.linalg.norm(cube_xy[t] - cube_xy[t-1]) > 0.002:
                    stop_t = t + 1
                    break
            print(f"Cube stopped around t={stop_t} (dist to target={dists[stop_t] if stop_t and stop_t < n else np.nan:.4f}m)")

            # Detailed robot press motion around stop_t
            t_start = max(0, (stop_t or n) - 35)
            print(f"Robot & cube around stop (t={t_start}..{n-1}):")
            for t in range(t_start, n):
                dz = eefs[t, 2] - eefs[t-1, 2] if t > 0 else 0.0
                d_btn = np.linalg.norm(eefs[t, :2] - btn_xy) if btn_xy is not None else np.nan
                print(f"  t={t:3d}: eef=({eefs[t,0]:+.3f},{eefs[t,1]:+.3f},{eefs[t,2]:+.4f}) dz={dz:+.4f} d_btn={d_btn:.3f} "
                      f"fing={fingers[t]:.3f} g={grips[t]:+.0f} | cube=({cube_xy[t,0]:+.3f},{cube_xy[t,1]:+.3f}) d_tgt={dists[t]:.4f} sp={speeds[t]:.4f}")

            # Plot trajectory + distance + speed + eef_z into a diagnostic image
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axs = plt.subplots(2, 2, figsize=(12, 9))
            # XY trajectory
            ax = axs[0, 0]
            sc_p = ax.scatter(cube_xy[valid, 0], cube_xy[valid, 1], c=np.arange(n)[valid], cmap="viridis", s=12)
            ax.plot(cube_xy[valid, 0], cube_xy[valid, 1], alpha=0.3, lw=1)
            if target_xy is not None:
                ax.scatter([target_xy[0]], [target_xy[1]], c="red", marker="x", s=120, label="target")
                circ = plt.Circle(target_xy, 0.06, color="red", fill=False, ls="--")
                ax.add_patch(circ)
            if btn_xy is not None:
                ax.scatter([btn_xy[0]], [btn_xy[1]], c="black", marker="s", s=100, label="button")
            ax.set_aspect("equal")
            ax.set_title(f"{ep_name} ({diff}) XY trajectory")
            ax.legend()
            plt.colorbar(sc_p, ax=ax, label="t")
            # dist to target vs t
            ax = axs[0, 1]
            ax.plot(dists, label="dist to target")
            ax.axhline(0.06, color="r", ls="--", label="0.06m")
            if stop_t: ax.axvline(stop_t, color="g", ls="--", label=f"stop t={stop_t}")
            ax.set_title("Cube distance to target vs t")
            ax.legend()
            # speed vs t
            ax = axs[1, 0]
            ax.plot(speeds, label="speed (m/step)")
            if stop_t: ax.axvline(stop_t, color="g", ls="--")
            ax.set_title("Cube speed vs t")
            # robot EEF z vs t
            ax = axs[1, 1]
            ax.plot(eefs[:, 2], label="eef z")
            if stop_t: ax.axvline(stop_t, color="g", ls="--", label=f"stop t={stop_t}")
            ax.set_title("Robot EEF z vs t")
            ax.legend()
            plt.tight_layout()
            plt.savefig(OUT_DIR / f"{ep_name}_traj.png", dpi=120)
            plt.close(fig)

            # Save contact sheet of 16 frames
            picks = np.linspace(0, n - 1, 16).astype(int)
            sheet = Image.new("RGB", (4 * 256, 4 * 256))
            for idx, t in enumerate(picks):
                rgb = g[f"timestep_{t}/obs/front_rgb"][()]
                im = Image.fromarray(rgb)
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, 140, 14], fill=(0, 0, 0))
                d.text((2, 1), f"t={t} z={eefs[t,2]:.3f} d={dists[t]:.2f}", fill=(255, 255, 0))
                sheet.paste(im, ((idx % 4) * 256, (idx // 4) * 256))
            sheet.save(OUT_DIR / f"{ep_name}_sheet.jpg")

            summary[ep_name] = {
                "diff": diff, "seed": seed, "n": n, "goal": goal,
                "btn_xy": btn_xy.tolist() if btn_xy is not None else None,
                "target_xy": target_xy.tolist() if target_xy is not None else None,
                "target_area": target_area,
                "visits": [(int(vt), round(float(vd), 4)) for vt, vd in visits],
                "stop_t": int(stop_t) if stop_t is not None else None,
                "pca_std": [round(float(np.sqrt(eigvals[1])), 4), round(float(np.sqrt(eigvals[0])), 4)],
            }
    (OUT_DIR / "demo_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved summary and plots to", OUT_DIR)


if __name__ == "__main__":
    main()
