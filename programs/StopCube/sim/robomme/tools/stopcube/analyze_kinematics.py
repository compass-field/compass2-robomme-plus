#!/usr/bin/env python3
"""Precise frame-by-frame kinematics & geometry dissection of StopCube Plus demos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tasks import plus_geo as pg


def height_points(frame: pg.Frame, table_z: float):
    """Return world xyz points (N, 3) and corresponding rgb (N, 3) and uv (N, 2) masked for robot."""
    d_m = np.asarray(frame.depth, dtype=float).squeeze() / 1000.0
    h, w = d_m.shape
    K = frame.K if frame.K is not None else np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
    ext = np.asarray(frame.extrinsic, dtype=float)
    R, t = ext[:, :3], ext[:, 3]
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    valid = (d_m > 0.05) & (d_m < 3.0)
    xc = (uu[valid] - K[0, 2]) * d_m[valid] / K[0, 0]
    yc = (vv[valid] - K[1, 2]) * d_m[valid] / K[1, 1]
    zc = d_m[valid]
    Pc = np.stack([xc, yc, zc], axis=-1)
    Pw = (Pc - t) @ R
    rgb = frame.rgb[valid]
    uv = np.stack([uu[valid], vv[valid]], axis=-1)
    # Keep workspace over table
    m = (Pw[:, 0] > -0.45) & (Pw[:, 0] < 0.42) & (Pw[:, 1] > -0.45) & (Pw[:, 1] < 0.45) & (Pw[:, 2] < table_z + 0.12)
    return Pw[m], rgb[m], uv[m]


def analyze():
    h5_path = Path("<DEV_ROOT>/sc/demos/h5/record_dataset_StopCube.h5")
    out_dir = Path("<DEV_ROOT>/sc/work/ana/demos")

    with h5py.File(h5_path, "r") as f:
        for epk in sorted(f.keys()):
            g = f[epk]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            n = len(ts)
            goal = g["setup/task_goal"][()][0]
            if isinstance(goal, bytes):
                goal = goal.decode()
            diff = g["setup/difficulty"][()]
            if isinstance(diff, bytes):
                diff = diff.decode()
            seed = int(g["setup/seed"][()])

            # Use plus_geo with smaller level_gap=0.008 on t=0 to identify static button, static target, and cube
            f0 = pg.frame_from_h5(g[ts[0]], "front", 0)
            sc0 = pg.detect(f0, level_gap=0.008)
            f5 = pg.frame_from_h5(g[ts[5]], "front", 5)
            sc5 = pg.detect(f5, level_gap=0.008)

            # Identify button (largest static object with top ~ 0.030-0.045, near robot or area > 35cm2)
            # Identify target (static object with lowest top ~ 0.010-0.020)
            # Identify cube (object that moved between t=0 and t=5)
            objs0 = sc0.objects
            objs5 = sc5.objects
            print(f"\n==================== {epk} ({diff}, seed={seed}, n={n}) ====================")
            print(f"Goal: {goal}")
            print("Objects at t=0 (level_gap=0.008):")
            for o in objs0:
                dmin5 = min(np.linalg.norm(np.asarray(o.xy) - np.asarray(o5.xy)) for o5 in objs5) if objs5 else 9.9
                print(f"  #{o.id}: xy=({o.xy[0]:+.4f},{o.xy[1]:+.4f}) top={o.top:.4f} area={o.area*1e4:.1f}cm2 "
                      f"L={o.length:.4f} W={o.width:.4f} col={o.colour['name']} disp5={dmin5:.4f}")

            # Classify roles from t=0..5
            button = max(objs0, key=lambda o: o.area if o.top > 0.022 else 0.0)
            # Target: static and low top (<0.022)
            rem = [o for o in objs0 if o.id != button.id]
            target = min(rem, key=lambda o: o.top)
            cube0 = [o for o in rem if o.id != target.id][0]
            btn_xy = np.array(button.xy, dtype=float)
            tgt_xy = np.array(target.xy, dtype=float)
            table_z = float(sc0.plane[2]) if hasattr(sc0, "plane") and len(sc0.plane) >= 3 else 0.0

            print(f"Classified: BUTTON xy={btn_xy.round(4)} top={button.top:.4f} | "
                  f"TARGET xy={tgt_xy.round(4)} top={target.top:.4f} r~{np.sqrt(target.area/np.pi):.4f} | "
                  f"CUBE0 xy={np.array(cube0.xy).round(4)} top={cube0.top:.4f} side~{np.sqrt(cube0.area):.4f}")

            # Track cube cleanly at every frame by taking points with z in [target.top + 0.005, 0.08]
            # and excluding circle around button (radius 0.09 m) and robot arm!
            cube_xy = []
            cube_z = []
            cube_npts = []
            btn_top_z = []
            eefs = []
            grippers = []
            for t in range(n):
                fr = pg.frame_from_h5(g[ts[t]], "front", t)
                eefs.append(fr.eef[:3].copy())
                grippers.append(fr.finger)
                Pw, rgb, uv = height_points(fr, table_z)
                # Exclude button neighborhood
                dbtn = np.linalg.norm(Pw[:, :2] - btn_xy[None, :], axis=1)
                # Also measure button cap height (within 3cm of button center, z < 0.045)
                bmask = (dbtn < 0.025) & (Pw[:, 2] < 0.045) & (Pw[:, 2] > 0.005)
                btn_top_z.append(float(np.percentile(Pw[bmask, 2], 90)) if bmask.sum() >= 3 else np.nan)

                # Exclude robot EEF cylinder (within 9cm of EEF xy if EEF is low)
                deef = np.linalg.norm(Pw[:, :2] - fr.eef[:2][None, :], axis=1)
                # Cube points: z above target top + 4mm (e.g. > 0.019) and < 0.050, far from button
                cmask = (Pw[:, 2] > target.top + 0.004) & (Pw[:, 2] < 0.055) & (dbtn > 0.085)
                if fr.eef[2] < 0.12:
                    cmask &= (deef > 0.06)
                pts = Pw[cmask]
                if len(pts) >= 5:
                    # Keep cluster closest to previous cube_xy (or cube0 at t=0)
                    prev = cube_xy[-1] if cube_xy and not np.isnan(cube_xy[-1][0]) else np.array(cube0.xy)
                    # Reject far outliers (> 0.08m from median or prev)
                    dists = np.linalg.norm(pts[:, :2] - prev[None, :], axis=1)
                    near = pts[dists < 0.09]
                    if len(near) < 5:
                        near = pts
                    cxy = np.median(near[:, :2], axis=0)
                    cz = float(np.percentile(near[:, 2], 90))
                    cube_xy.append(cxy)
                    cube_z.append(cz)
                    cube_npts.append(len(near))
                else:
                    cube_xy.append(np.array([np.nan, np.nan]))
                    cube_z.append(np.nan)
                    cube_npts.append(0)

            cube_xy = np.array(cube_xy)
            eefs = np.array(eefs)
            btn_top_z = np.array(btn_top_z)
            dist_to_tgt = np.linalg.norm(cube_xy - tgt_xy[None, :], axis=1)
            step_disp = np.concatenate([[0.0], np.linalg.norm(np.diff(cube_xy, axis=0), axis=1)])

            # Find local minima of dist_to_tgt (visits!)
            # Smooth slightly? No, raw 1-frame check is better to see exact geometry!
            print(f"\nCube trajectory stats:")
            print(f"  x range: [{np.nanmin(cube_xy[:,0]):+.4f}, {np.nanmax(cube_xy[:,0]):+.4f}] (span={np.nanmax(cube_xy[:,0])-np.nanmin(cube_xy[:,0]):.4f}m)")
            print(f"  y range: [{np.nanmin(cube_xy[:,1]):+.4f}, {np.nanmax(cube_xy[:,1]):+.4f}] (span={np.nanmax(cube_xy[:,1])-np.nanmin(cube_xy[:,1]):.4f}m)")
            print(f"  speed (m/s): min={np.nanmin(step_disp[1:-5])*20:.3f}, p10={np.nanpercentile(step_disp[1:-5],10)*20:.3f}, "
                  f"med={np.nanmedian(step_disp[1:-5])*20:.3f}, p90={np.nanpercentile(step_disp[1:-5],90)*20:.3f}, max={np.nanmax(step_disp[1:-5])*20:.3f}")
            print(f"  cube top z median: {np.nanmedian(cube_z):.4f} m, min npts: {min(cube_npts)}")

            # Detect all local minima where dist_to_tgt < 0.06m (or any local min within 0.12m)
            visits = []
            near_misses = []
            for t in range(n):
                lo = max(0, t - 3)
                hi = min(n, t + 4)
                if dist_to_tgt[t] == np.nanmin(dist_to_tgt[lo:hi]):
                    if dist_to_tgt[t] < 0.045:
                        if not visits or t - visits[-1][0] >= 5:
                            visits.append((t, float(dist_to_tgt[t]), float(step_disp[t] * 20)))
                    elif dist_to_tgt[t] < 0.12:
                        if not near_misses or t - near_misses[-1][0] >= 5:
                            near_misses.append((t, float(dist_to_tgt[t]), float(step_disp[t] * 20)))

            print(f"\nVisits (local min dist < 0.045m): count={len(visits)}")
            for i, (t, d, spd) in enumerate(visits, 1):
                dt = t - visits[i - 2][0] if i > 1 else 0
                # Compute dwell steps inside 0.025, 0.04, 0.06 m around t
                w25 = sum(1 for k in range(max(0, t - 10), min(n, t + 11)) if dist_to_tgt[k] < 0.025)
                w40 = sum(1 for k in range(max(0, t - 10), min(n, t + 11)) if dist_to_tgt[k] < 0.040)
                w60 = sum(1 for k in range(max(0, t - 10), min(n, t + 11)) if dist_to_tgt[k] < 0.060)
                # Velocity vector through target
                vvec = (cube_xy[min(n - 1, t + 1)] - cube_xy[max(0, t - 1)]) / max(1, min(n - 1, t + 1) - max(0, t - 1)) * 20
                print(f"  visit #{i:2d}: t={t:3d} (dt={dt:3d}) min_dist={d:.4f}m spd={spd:.3f}m/s "
                      f"v=({vvec[0]:+.2f},{vvec[1]:+.2f}) dwell(<2.5/4/6cm)={w25}/{w40}/{w60} steps")
            if near_misses:
                print(f"Near-misses (0.045 <= dist < 0.12m): {near_misses}")

            # Check when cube STOPS (last frames) and when button depth drops!
            print("\nLast 15 steps (button press & stop timing):")
            for t in range(max(0, n - 15), n):
                eef_btn_d = float(np.linalg.norm(eefs[t, :2] - btn_xy))
                print(f"  t={t:3d}: eef_z={eefs[t,2]:.4f} eef_btn_xy_err={eef_btn_d:.4f} btn_top_z={btn_top_z[t]:.4f} | "
                      f"cube=({cube_xy[t,0]:+.4f},{cube_xy[t,1]:+.4f}) dist_tgt={dist_to_tgt[t]:.4f} step_disp={step_disp[t]:.4f}")

            # Check button hover height & xy offset during "remain static"
            subgoals = [g[tk]["info"]["simple_subgoal"][()].decode() if isinstance(g[tk]["info"]["simple_subgoal"][()], bytes) else str(g[tk]["info"]["simple_subgoal"][()]) for tk in ts]
            static_ts = [t for t, s in enumerate(subgoals) if "static" in s]
            if static_ts:
                st_eef = eefs[static_ts]
                st_grip = [grippers[t] for t in static_ts]
                print(f"\nRemain-static phase t=[{static_ts[0]}..{static_ts[-1]}]:")
                print(f"  eef_xy mean={st_eef[:,:2].mean(0).round(4)} (offset from btn_xy={(st_eef[:,:2].mean(0)-btn_xy).round(4)})")
                print(f"  eef_z min={st_eef[:,2].min():.4f} max={st_eef[:,2].max():.4f} end={st_eef[-1,2]:.4f}")
                print(f"  grip start={st_grip[0]:.4f} end={st_grip[-1]:.4f}")

            # Plot trajectory top-down diagram (512x512 PNG)
            img = Image.new("RGB", (512, 512), (25, 25, 30))
            draw = ImageDraw.Draw(img)
            # World range [-0.4, 0.3] x [-0.4, 0.3] -> 512x512
            def w2p(xy):
                px = int(round((xy[0] + 0.42) / 0.75 * 512))
                py = int(round((0.35 - xy[1]) / 0.75 * 512))
                return (px, py)
            # Draw grid
            for v in np.arange(-0.4, 0.35, 0.1):
                p1, p2 = w2p((v, -0.4)), w2p((v, 0.35))
                draw.line([p1, p2], fill=(45, 45, 55))
                p1, p2 = w2p((-0.42, v)), w2p((0.33, v))
                draw.line([p1, p2], fill=(45, 45, 55))
            # Draw button
            bp = w2p(btn_xy)
            draw.rectangle([bp[0]-15, bp[1]-15, bp[0]+15, bp[1]+15], outline=(200, 200, 200), width=2)
            draw.text((bp[0]-20, bp[1]-28), "BTN", fill=(220, 220, 220))
            # Draw target ring (with radius from area)
            tp = w2p(tgt_xy)
            tr_px = max(6, int(round(np.sqrt(target.area / np.pi) / 0.75 * 512)))
            draw.ellipse([tp[0]-tr_px, tp[1]-tr_px, tp[0]+tr_px, tp[1]+tr_px], outline=(180, 80, 255), width=3)
            draw.text((tp[0]+tr_px+3, tp[1]-6), "TGT", fill=(200, 120, 255))
            # Draw cube path color-coded by time (blue -> green -> yellow -> red)
            for t in range(1, n):
                frac = t / max(1, n - 1)
                col = (int(255 * frac), int(255 * (1 - abs(2 * frac - 1))), int(255 * (1 - frac)))
                draw.line([w2p(cube_xy[t - 1]), w2p(cube_xy[t])], fill=col, width=2)
            # Mark start & end
            sp, ep_pt = w2p(cube_xy[0]), w2p(cube_xy[-1])
            draw.ellipse([sp[0]-5, sp[1]-5, sp[0]+5, sp[1]+5], fill=(0, 200, 255))
            draw.text((sp[0]+6, sp[1]-6), "t=0", fill=(0, 200, 255))
            draw.ellipse([ep_pt[0]-5, ep_pt[1]-5, ep_pt[0]+5, ep_pt[1]+5], fill=(255, 50, 50))
            draw.text((ep_pt[0]+6, ep_pt[1]+6), f"t={n-1}", fill=(255, 80, 80))
            draw.text((10, 10), f"{epk} ({diff}) {goal}", fill=(255, 255, 255))
            img.save(out_dir / f"{epk}_path.png")

if __name__ == "__main__":
    analyze()
