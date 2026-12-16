#!/usr/bin/env python3
"""Deep M1 quantitative metrics on PickXtimes Plus demos:
- Object geometry (heights, areas, colors) at t=0 and end
- Do distractors or button ever move?
- Target pad depth height & visibility in front AND wrist cameras during placement
- Exact target pad velocity / acceleration / orbit regularity
- Exact release offset between EEF and target pad at open_cmd
"""
import json
import sys
from pathlib import Path
import h5py
import numpy as np

CODE = Path("<DEV_ROOT>/px/code/sim/robomme")
sys.path.insert(0, str(CODE))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/px/demos/h5/record_dataset_PickXtimes.h5")


def decode_str(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.size > 0:
        x = v.ravel()[0]
        return x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
    return str(v)


def unproj_mask(mask, depth_mm, K, ext):
    ys, xs = np.where(mask)
    if len(xs) < 5:
        return None
    d = depth_mm[ys, xs].astype(float) / 1000.0
    ok = (d > 0.05) & (d < 2.0)
    if ok.sum() < 5:
        return None
    xs, ys, d = xs[ok], ys[ok], d[ok]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pc = np.stack([(xs - cx) * d / fx, (ys - cy) * d / fy, d], axis=1)
    R, t = ext[:, :3], ext[:, 3]
    return (pc - t[None, :]) @ R


def purple_mask(rgb):
    r, g, b = rgb[:, :, 0].astype(float), rgb[:, :, 1].astype(float), rgb[:, :, 2].astype(float)
    return (r > 120) & (b > 140) & ((r - g) > 35) & ((b - g) > 45)


with h5py.File(H5_PATH, "r") as f:
    for epk in sorted(f.keys()):
        g = f[epk]
        meta = json.loads(decode_str(g["setup/episode_metadata"][()]))
        Kf = np.array(g["setup/front_camera_intrinsic"][()], dtype=float)
        Kw = np.array(g["setup/wrist_camera_intrinsic"][()], dtype=float)
        ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        T = len(ts)
        print(f"\n==================== {epk} ({meta.get('difficulty')}) ====================")

        # Compare t=0 vs t=T-1 static objects using plus_geo
        sc0 = pg.detect(pg.frame_from_h5(g[ts[0]], "front", 0))
        sc1 = pg.detect(pg.frame_from_h5(g[ts[T - 1]], "front", T - 1))
        print("  t=0 objects:")
        for o in sc0.objects:
            print(f"    id={o.id} xy={np.round(o.xy,3)} top={o.top:.4f} area={o.area*1e4:.1f}cm2 col={o.colour['name']} rgb={o.colour['rgb']}")
        print("  t=end objects (checking if distractors/button moved):")
        for o in sc1.objects:
            # Find closest in sc0
            dists = [np.linalg.norm(np.array(o.xy) - np.array(o0.xy)) for o0 in sc0.objects]
            j = int(np.argmin(dists))
            print(f"    id={o.id} xy={np.round(o.xy,3)} top={o.top:.4f} col={o.colour['name']} | closest_t0=#{sc0.objects[j].id}({sc0.objects[j].colour['name']}) d={dists[j]:.4f}m")

        # Check every open_cmd (release moment): front & wrist target visibility, offset from EEF, target speed right before release
        act_g = [float(np.array(g[tk]["action/joint_action"][()]).ravel()[-1]) for tk in ts]
        opens = [t for t in range(1, T) if act_g[t] > 0 and act_g[t - 1] < 0]
        print(f"  Release events ({len(opens)}):")
        for k_idx, to in enumerate(opens):
            # Look at to-10, to-5, to, to+15
            row = []
            for dt in (-10, -5, 0, 15):
                t = max(0, min(T - 1, to + dt))
                tg = g[ts[t]]
                frgb = np.array(tg["obs/front_rgb"][()], dtype=np.uint8)
                fdep = np.array(tg["obs/front_depth"][()], dtype=np.int16).squeeze()
                fext = np.array(tg["obs/front_camera_extrinsic"][()], dtype=float)
                wrgb = np.array(tg["obs/wrist_rgb"][()], dtype=np.uint8)
                wdep = np.array(tg["obs/wrist_depth"][()], dtype=np.int16).squeeze()
                wext = np.array(tg["obs/wrist_camera_extrinsic"][()], dtype=float)
                eef = np.array(tg["obs/eef_state"][()], dtype=float).ravel()[:3]
                pf = unproj_mask(purple_mask(frgb), fdep, Kf, fext)
                pw = unproj_mask(purple_mask(wrgb), wdep, Kw, wext)
                cf = np.median(pf, axis=0) if pf is not None else None
                cw = np.median(pw, axis=0) if pw is not None else None
                df = f"{np.linalg.norm(eef[:2]-cf[:2]):.3f}" if cf is not None else "NONE"
                dw = f"{np.linalg.norm(eef[:2]-cw[:2]):.3f}" if cw is not None else "NONE"
                nf = len(pf) if pf is not None else 0
                nw = len(pw) if pw is not None else 0
                row.append(f"dt={dt:+3d}:eef_z={eef[2]:.3f} F(n={nf:3d},d={df}) W(n={nw:4d},d={dw})")
            print(f"    rel#{k_idx+1} @{to:4d}: " + " | ".join(row))

        # Fit ellipse / check speed profile during first moving segment (t=0..90) for ep 1 & 2
        if meta.get("difficulty") != "easy":
            pts = []
            for t in range(0, min(200, T), 2):
                tg = g[ts[t]]
                frgb = np.array(tg["obs/front_rgb"][()], dtype=np.uint8)
                fdep = np.array(tg["obs/front_depth"][()], dtype=np.int16).squeeze()
                fext = np.array(tg["obs/front_camera_extrinsic"][()], dtype=float)
                pf = unproj_mask(purple_mask(frgb), fdep, Kf, fext)
                if pf is not None and len(pf) > 30:
                    pts.append((t, np.median(pf[:, 0]), np.median(pf[:, 1]), np.median(pf[:, 2])))
            pts = np.array(pts)
            if len(pts) > 5:
                print(f"  Target pad z (median world z): med={np.median(pts[:,3]):.4f}, range=[{pts[:,3].min():.4f}, {pts[:,3].max():.4f}]")
                # Check consecutive step displacements (dt=0.1s)
                dxy = np.diff(pts[:, 1:3], axis=0)
                dt = np.diff(pts[:, 0]) / 20.0
                spds = np.linalg.norm(dxy, axis=1) / dt
                # Also check curvature / turning rate
                angles = np.arctan2(dxy[:, 1], dxy[:, 0])
                dang = np.unwrap(angles)
                omega = np.diff(dang) / dt[:-1]
                print(f"  t=0..200 target speed (dt=0.1s): med={np.median(spds):.3f}, max={spds.max():.3f} m/s; angular vel med={np.median(omega):.3f} rad/s (period~{2*np.pi/max(abs(np.median(omega)),1e-3):.2f}s)")
