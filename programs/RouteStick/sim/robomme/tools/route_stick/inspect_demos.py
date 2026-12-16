#!/usr/bin/env python3
"""Deep M1 quantitative & visual dissection of all released RouteStick Plus H5 demos."""
import json, os, sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "<DEV_ROOT>/rs/code/sim/robomme")
import perception
from plus_episode import PlusKinematics, BASE_POSE

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")
OUT_DIR = Path("<DEV_ROOT>/rs/work/ana/m1")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def backproject(depth_mm, K, ext):
    """Return world xyz (H, W, 3) and valid mask."""
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = (d > 0.05) & (d < 3.0)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xc = (u - cx) * d / fx
    yc = (v - cy) * d / fy
    zc = d
    pts_c = np.stack([xc, yc, zc], axis=-1)
    R = ext[:, :3]
    t = ext[:, 3]
    # p_c = R p_w + t  =>  p_w = R^T (p_c - t)
    pts_w = np.einsum("ij,hwj->hwi", R.T, pts_c - t)
    return pts_w, valid


def make_sheet(frames, labels, cols=6, scale=1):
    h, w = frames[0].shape[:2]
    h, w = h * scale, w * scale
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), (20, 20, 20))
    for i, (fr, lbl) in enumerate(zip(frames, labels)):
        im = Image.fromarray(fr)
        if scale != 1:
            im = im.resize((w, h), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, min(w, 160), 14], fill=(0, 0, 0))
        dr.text((2, 1), str(lbl), fill=(255, 255, 0))
        canvas.paste(im, ((i % cols) * w, (i // cols) * h))
    return canvas


def main():
    kin_v3 = PlusKinematics()
    # Also test panda_stick.urdf with mplib
    import mani_skill, mplib
    stick_urdf = os.path.join(os.path.dirname(mani_skill.__file__), "assets", "robots", "panda", "panda_stick.urdf")
    print("stick_urdf exists:", os.path.exists(stick_urdf))

    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            s = g["setup"]
            raw_meta = s["episode_metadata"][()]
            meta = json.loads(raw_meta.decode() if isinstance(raw_meta, (bytes, np.bytes_)) else str(raw_meta))
            K_f = np.asarray(s["front_camera_intrinsic"][()], dtype=float)
            K_w = np.asarray(s["wrist_camera_intrinsic"][()], dtype=float)
            tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            n = len(tkeys)
            is_vid = np.array([bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys])
            n_vid = int(is_vid.sum())
            eef = np.array([g[tk]["obs/eef_state"][()] for tk in tkeys])
            quat = np.array([g[tk]["obs/eef_state_raw/quat"][()] for tk in tkeys])
            q = np.array([g[tk]["obs/joint_state"][()] for tk in tkeys])
            nat_step = np.array([int(g[tk]["info/native_control_step"][()]) for tk in tkeys])
            bound = np.array([bool(g[tk]["info/is_subgoal_boundary"][()]) for tk in tkeys])
            ext_f0 = np.asarray(g[tkeys[0]]["obs/front_camera_extrinsic"][()], dtype=float)
            ext_fe = np.asarray(g[tkeys[n_vid]]["obs/front_camera_extrinsic"][()], dtype=float)

            # Check FK accuracy of PlusKinematics (panda_v3) across episode
            kin_v3.calibrate(q[n_vid], eef[n_vid, :3])
            fk_errs = [np.linalg.norm(kin_v3.fk(q[i]) - eef[i, :3]) for i in range(n_vid, n)]
            fk_pos_v3 = np.array([kin_v3.fk_pose(q[i])[0] for i in range(n_vid, n)])
            # Raw offset between panda_v3 tcp and eef_state
            raw_off_0 = eef[n_vid, :3] - fk_pos_v3[0]
            print(f"\n==================== {ep} ({meta.get('difficulty')}, seed={meta.get('seed')}) ====================")
            print(f"n_vid={n_vid}, n_exec={n - n_vid}, front_ext diff(vid0 vs exec0)={np.abs(ext_f0 - ext_fe).max():.6f}")
            print(f"FK(panda_v3) raw_off_0={raw_off_0.round(5)}, exec err max={max(fk_errs):.5f} m, mean={np.mean(fk_errs):.5f} m")
            print(f"exec quat[0]={quat[n_vid].round(4)}, quat range: min={quat[n_vid:].min(0).round(3)}, max={quat[n_vid:].max(0).round(3)}")
            print(f"exec rpy[0]={eef[n_vid, 3:].round(4)}, rpy min={eef[n_vid:, 3:].min(0).round(3)}, max={eef[n_vid:, 3:].max(0).round(3)}")

            # Measure tool/stick tip height at t=0 (video) and t=n_vid (exec) from front & wrist depth!
            for phase_name, tidx in [("vid0", 0), ("exec0", n_vid)]:
                d_f = g[tkeys[tidx]]["obs/front_depth"][()]
                rgb_f = g[tkeys[tidx]]["obs/front_rgb"][()]
                ext_f = np.asarray(g[tkeys[tidx]]["obs/front_camera_extrinsic"][()], dtype=float)
                pts_f, val_f = backproject(d_f, K_f, ext_f)
                # Look at points directly beneath TCP x,y (within 6cm xy) with z between 0.04 and 0.48
                tcp = eef[tidx, :3]
                dxy = np.hypot(pts_f[..., 0] - tcp[0], pts_f[..., 1] - tcp[1])
                # Tool/stick below tcp: z < tcp[2] + 0.02 and z > 0.14 (above boards)
                stick_m = val_f & (dxy < 0.08) & (pts_f[..., 2] > 0.14) & (pts_f[..., 2] < tcp[2] + 0.02)
                if stick_m.any():
                    z_stick = pts_f[stick_m, 2]
                    x_stick = pts_f[stick_m, 0]
                    y_stick = pts_f[stick_m, 1]
                    z_tip = np.percentile(z_stick, 1)
                    tip_sel = stick_m & (pts_f[..., 2] <= z_tip + 0.015)
                    tip_xy = pts_f[tip_sel, :2].mean(0)
                    print(f"  [{phase_name}] front depth stick below tcp={tcp.round(3)}: z_min={z_stick.min():.4f}, z_p1={z_tip:.4f}, len_below_tcp={tcp[2]-z_tip:.4f}, tip_xy={tip_xy.round(4)}")
                # Also check wrist depth at reset!
                d_w = g[tkeys[tidx]]["obs/wrist_depth"][()]
                ext_w = np.asarray(g[tkeys[tidx]]["obs/wrist_camera_extrinsic"][()], dtype=float)
                pts_w, val_w = backproject(d_w, K_w, ext_w)
                dxy_w = np.hypot(pts_w[..., 0] - tcp[0], pts_w[..., 1] - tcp[1])
                stick_mw = val_w & (dxy_w < 0.08) & (pts_w[..., 2] > 0.14) & (pts_w[..., 2] < tcp[2] + 0.02)
                if stick_mw.any():
                    z_sw = pts_w[stick_mw, 2]
                    print(f"  [{phase_name}] wrist depth stick below tcp: z_min={z_sw.min():.4f}, z_p1={np.percentile(z_sw, 1):.4f}, len_below_tcp={tcp[2]-np.percentile(z_sw, 1):.4f}")

                # Analyze table & boards from front depth
                # Table: z near 0
                in_ws = val_f & (pts_f[..., 0] > -0.40) & (pts_f[..., 0] < 0.30) & (pts_f[..., 1] > -0.45) & (pts_f[..., 1] < 0.45)
                low_pts = pts_f[in_ws & (pts_f[..., 2] < 0.03)]
                table_z = float(np.median(low_pts[:, 2])) if len(low_pts) else 0.0
                # Boards: z between 0.03 and 0.18
                board_m = in_ws & (pts_f[..., 2] > table_z + 0.025) & (pts_f[..., 2] < table_z + 0.22)
                if board_m.any():
                    bz = pts_f[board_m, 2]
                    print(f"  [{phase_name}] table_z={table_z:.4f}, board pts={board_m.sum()}, z_p50={np.median(bz):.4f}, z_p95={np.percentile(bz,95):.4f}, z_max={bz.max():.4f}")

            # Trajectory analysis: dwell times, speeds, z during drawing
            for phase_name, sl in [("vid", slice(0, n_vid)), ("exec", slice(n_vid, n))]:
                pe = eef[sl, :3]
                re = eef[sl, 3:]
                qe = q[sl]
                dp = np.linalg.norm(np.diff(pe, axis=0), axis=1)
                dxy = np.linalg.norm(np.diff(pe[:, :2], axis=0), axis=1)
                # Find low-z drawing steps
                z_low = np.percentile(pe[:, 2], 15)
                on_draw = pe[:, 2] < z_low + 0.02
                draw_idx = np.where(on_draw)[0]
                print(f"  [{phase_name}] draw z_med={np.median(pe[on_draw,2]):.4f}, z_min={pe[on_draw,2].min():.4f}, draw frames={on_draw.sum()}/{len(pe)} (first={draw_idx[0]}, last={draw_idx[-1]}), xy step med={np.median(dxy[on_draw[:-1]]):.4f} m/step, max={dxy.max():.4f} m/step")

                # Print waypoint visits (subgoal boundaries)
                b_idx = np.where(bound[sl])[0]
                print(f"  [{phase_name}] subgoal boundaries ({len(b_idx)}):")
                prev_bi = 0
                for bi in b_idx:
                    # measure how many steps before bi had speed < 0.002 m/step (dwell)
                    dwell = 0
                    for k in range(bi, max(prev_bi, bi - 80), -1):
                        if k > 0 and np.linalg.norm(pe[k] - pe[bi]) < 0.005:
                            dwell += 1
                        else:
                            break
                    sg = g[tkeys[(0 if phase_name == "vid" else n_vid) + bi]]["info/simple_subgoal"][()]
                    if isinstance(sg, (bytes, np.bytes_)): sg = sg.decode()
                    print(f"    step={bi:4d} (dt={bi-prev_bi:3d}, dwell={dwell:2d}) p={pe[bi].round(4).tolist()} yaw={re[bi,2]:.3f} sg={sg!r}")
                    prev_bi = bi

            # Save visual contact sheets: vid front, exec front, exec wrist, plus zoomed crops at vid0/exec0
            vid_idx = np.linspace(0, n_vid - 1, min(24, n_vid)).round().astype(int)
            exec_idx = np.linspace(n_vid, n - 1, min(30, n - n_vid)).round().astype(int)
            make_sheet([g[tkeys[i]]["obs/front_rgb"][()] for i in vid_idx],
                       [f"v{i} z={eef[i,2]:.2f}" for i in vid_idx], cols=6).save(OUT_DIR / f"{ep}_vid_front.png")
            make_sheet([g[tkeys[i]]["obs/front_rgb"][()] for i in exec_idx],
                       [f"e{i-n_vid} z={eef[i,2]:.2f}" for i in exec_idx], cols=6).save(OUT_DIR / f"{ep}_exec_front.png")
            make_sheet([g[tkeys[i]]["obs/wrist_rgb"][()] for i in exec_idx[:18]],
                       [f"w{i-n_vid}" for i in exec_idx[:18]], cols=6).save(OUT_DIR / f"{ep}_exec_wrist.png")
            # Save side-by-side vid0 vs exec0 front and wrist
            v0f, e0f = g[tkeys[0]]["obs/front_rgb"][()], g[tkeys[n_vid]]["obs/front_rgb"][()]
            v0w, e0w = g[tkeys[0]]["obs/wrist_rgb"][()], g[tkeys[n_vid]]["obs/wrist_rgb"][()]
            pair = np.vstack([np.hstack([v0f, e0f]), np.hstack([v0w, e0w])])
            Image.fromarray(pair).save(OUT_DIR / f"{ep}_vid0_vs_exec0.png")

if __name__ == "__main__":
    main()
