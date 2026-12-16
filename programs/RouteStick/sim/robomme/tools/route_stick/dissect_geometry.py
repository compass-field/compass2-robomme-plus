#!/usr/bin/env python3
"""Measure exact stick length, board poses/heights/motion, target layout, and expert (x,y,z,yaw) trajectories in Plus H5 demos."""
import json
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")


def backproject(depth_mm, K, ext):
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = (d > 0.02) & (d < 3.0)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts_c = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], axis=-1)
    R, t = ext[:, :3], ext[:, 3]
    pts_w = np.einsum("ij,hwj->hwi", R.T, pts_c - t)
    return pts_w, valid


def measure_stick_from_wrist(depth_mm, rgb, K, ext, tcp):
    """At home pose, the stick extends downward into the wrist image! Measure its 3D tip."""
    pts_w, valid = backproject(depth_mm, K, ext)
    dxy = np.hypot(pts_w[..., 0] - tcp[0], pts_w[..., 1] - tcp[1])
    d_m = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    cam_p = -ext[:, :3].T @ ext[:, 3]
    # Stick pixels: in wrist view, depth < 0.42 m and z > 0.18 m
    m = valid & (d_m < 0.42) & (pts_w[..., 2] > 0.18) & (dxy < 0.08)
    if not m.any():
        return {"found": False, "cam_p": np.round(cam_p, 4).tolist()}
    zs = pts_w[m, 2]
    z_min = float(np.percentile(zs, 0.5))
    tip_m = m & (pts_w[..., 2] <= z_min + 0.012)
    tip_xyz = pts_w[tip_m].mean(0)
    return {
        "found": True,
        "n_px": int(m.sum()),
        "z_min": round(z_min, 4),
        "z_max": round(float(zs.max()), 4),
        "tcp_z": round(float(tcp[2]), 4),
        "tip_above_tcp": round(float(z_min - tcp[2]), 4),
        "tip_xyz": np.round(tip_xyz, 4).tolist(),
    }


def detect_boards_and_targets(depth_mm, rgb, K, ext):
    pts_w, valid = backproject(depth_mm, K, ext)
    ws = valid & (pts_w[..., 0] > -0.40) & (pts_w[..., 0] < 0.25) & (pts_w[..., 1] > -0.45) & (pts_w[..., 1] < 0.45)
    table_z = float(np.median(pts_w[ws & (pts_w[..., 2] < 0.025), 2]))

    cell = 0.004
    x0, y0 = -0.40, -0.45
    nx, ny = int(0.65 / cell), int(0.90 / cell)
    hmap = np.full((nx, ny), -1.0)
    mask_b = ws & (pts_w[..., 2] > table_z + 0.03) & (pts_w[..., 2] < table_z + 0.25)
    ix = np.clip(((pts_w[mask_b, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts_w[mask_b, 1] - y0) / cell).astype(int), 0, ny - 1)
    np.maximum.at(hmap, (ix, iy), pts_w[mask_b, 2] - table_z)
    lbl, nlab = ndimage.label(hmap > 0.03)
    boards = []
    for k in range(1, nlab + 1):
        c = lbl == k
        if c.sum() < 10:
            continue
        hs = hmap[c]
        top_c = c & (hmap >= np.percentile(hs, 85) - 0.008)
        txs = x0 + (np.where(top_c)[0] + 0.5) * cell
        tys = y0 + (np.where(top_c)[1] + 0.5) * cell
        pts2 = np.column_stack([txs, tys])
        ctr = pts2.mean(0)
        cov = np.cov((pts2 - ctr).T) if len(pts2) > 2 else np.eye(2)
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, 1]
        proj_maj = (pts2 - ctr) @ major
        proj_min = (pts2 - ctr) @ evecs[:, 0]
        yaw = float(np.degrees(np.arctan2(major[1], major[0])))
        boards.append({
            "xy": np.round(ctr, 4).tolist(),
            "top_h": round(float(np.percentile(hs, 95)), 4),
            "len": round(float(proj_maj.max() - proj_maj.min() + cell), 4),
            "wid": round(float(proj_min.max() - proj_min.min() + cell), 4),
            "yaw_deg": round(yaw, 1),
            "n_top": int(top_c.sum()),
        })
    boards.sort(key=lambda b: b["xy"][1])

    r = rgb[..., 0].astype(float)
    g = rgb[..., 1].astype(float)
    b = rgb[..., 2].astype(float)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-5)
    t_mask = ws & (pts_w[..., 2] > table_z + 0.002) & (pts_w[..., 2] < table_z + 0.025) & (sat < 0.25) & (mx > 110)
    tlbl, tn = ndimage.label(t_mask)
    targets = []
    for k in range(1, tn + 1):
        c = tlbl == k
        if c.sum() < 12:
            continue
        pw = pts_w[c]
        targets.append({
            "xy": np.round(np.median(pw[:, :2], axis=0), 4).tolist(),
            "z": round(float(np.median(pw[:, 2])), 4),
            "n_px": int(c.sum()),
        })
    targets.sort(key=lambda t: t["xy"][1])
    return table_z, boards, targets


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            s = g["setup"]
            raw_meta = s["episode_metadata"][()]
            meta = json.loads(raw_meta.decode() if isinstance(raw_meta, (bytes, np.bytes_)) else str(raw_meta))
            K_f = np.asarray(s["front_camera_intrinsic"][()], dtype=float)
            K_w = np.asarray(s["wrist_camera_intrinsic"][()], dtype=float)
            tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            is_vid = np.array([bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys])
            n_vid = int(is_vid.sum())
            eef = np.array([g[tk]["obs/eef_state"][()] for tk in tkeys])
            diff = meta.get("difficulty")
            print(f"\n==================== {ep} ({diff}) ====================")
            for pname, tidx in [("vid0", 0), ("exec0", n_vid)]:
                dw = g[tkeys[tidx]]["obs/wrist_depth"][()]
                rgbw = g[tkeys[tidx]]["obs/wrist_rgb"][()]
                extw = np.asarray(g[tkeys[tidx]]["obs/wrist_camera_extrinsic"][()], dtype=float)
                st = measure_stick_from_wrist(dw, rgbw, K_w, extw, eef[tidx, :3])
                print(f"  [{pname}] stick(wrist): {st}")

                df = g[tkeys[tidx]]["obs/front_depth"][()]
                rgbf = g[tkeys[tidx]]["obs/front_rgb"][()]
                extf = np.asarray(g[tkeys[tidx]]["obs/front_camera_extrinsic"][()], dtype=float)
                tz, boards, targets = detect_boards_and_targets(df, rgbf, K_f, extf)
                print(f"  [{pname}] table_z={tz:.4f}, {len(boards)} boards, {len(targets)} targets")
                for i, b in enumerate(boards):
                    print(f"    B{i}: xy={b['xy']} h={b['top_h']} len={b['len']} wid={b['wid']} yaw={b['yaw_deg']}deg")
                for i, t in enumerate(targets):
                    print(f"    T{i}: xy={t['xy']} z={t['z']} n_px={t['n_px']}")
                if len(targets) >= 2:
                    tpts = np.array([t["xy"] for t in targets if t["xy"][0] > -0.35])
                    if len(tpts) >= 2:
                        dists = np.linalg.norm(np.diff(tpts, axis=0), axis=1)
                        line_v = tpts[-1] - tpts[0]
                        line_yaw = float(np.degrees(np.arctan2(line_v[1], line_v[0])) - 90.0)
                        print(f"    target spacings: {np.round(dists, 4).tolist()}, line_yaw_vs_y={line_yaw:.2f} deg")

            pe = eef[n_vid:, :3]
            ye = eef[n_vid:, 5]
            z_draw = float(np.percentile(pe[:, 2], 20))
            print(f"  [exec traj] z_draw(p20)={z_draw:.4f}, z p[5,20,50,80,95]={np.percentile(pe[:,2], [5,20,50,80,95]).round(4).tolist()}")
            print("  [exec sample every 35 steps]:")
            for k in range(0, len(pe), 35):
                print(f"    e={k:4d}: p={pe[k].round(4).tolist()} yaw={ye[k]:+.3f} rad ({np.degrees(ye[k]):+6.1f} deg)")

            if ep == "episode_2":
                print("  [episode_2 board 3 motion tracking every 10 exec steps from e=440..660]:")
                extf = np.asarray(g[tkeys[n_vid]]["obs/front_camera_extrinsic"][()], dtype=float)
                for k in range(440, 660, 10):
                    tk = tkeys[n_vid + k]
                    df = g[tk]["obs/front_depth"][()]
                    rgbf = g[tk]["obs/front_rgb"][()]
                    _, bds, _ = detect_boards_and_targets(df, rgbf, K_f, extf)
                    cand = [b for b in bds if b["xy"][1] > 0.10 and b["xy"][0] > -0.35]
                    binfo = cand[-1]["xy"] if cand else None
                    print(f"    e={k:4d}: tcp={pe[k].round(3).tolist()} yaw={np.degrees(ye[k]):+6.1f} deg  B3_xy={binfo}")

if __name__ == "__main__":
    main()
