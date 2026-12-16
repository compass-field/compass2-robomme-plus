#!/usr/bin/env python3
"""Test exact cylinder surface least-squares fitting of the stick in panda_hand frame
on wrist_depth (t=0), front_depth (descent/mid), and fused front+wrist across ep0, ep1, ep2."""
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

H5_PATH = Path("<DEV_ROOT>/pl/demos/h5/record_dataset_PatternLock.h5")

def unproject(depth_mm, K, ext34):
    H, W = depth_mm.shape
    z = depth_mm.astype(np.float64) * 0.001
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    xc = (u - K[0, 2]) * z / K[0, 0]
    yc = (v - K[1, 2]) * z / K[1, 1]
    Pc = np.stack([xc, yc, z], axis=-1)
    Rm = ext34[:, :3]
    t = ext34[:, 3]
    Pw = np.einsum("ij,hwj->hwi", Rm.T, Pc - t)
    return Pw, z > 0.01

def read_str(v):
    if isinstance(v, bytes): return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray): return read_str(v.reshape(-1)[0])
    return str(v)

def hand_frame(eef_pos, quat_wxyz):
    Rm = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
    p_hand = eef_pos - Rm @ np.array([0.0, 0.0, 0.15])
    return p_hand, Rm

def extract_wrist_stick_pts(obs, K_w):
    eef = np.asarray(obs["eef_state"][()], dtype=float)[:3]
    q = np.asarray(obs["eef_state_raw"]["quat"][()], dtype=float)
    p_hand, Rm = hand_frame(eef, q)
    wdep = np.asarray(obs["wrist_depth"][()], dtype=np.float64).squeeze()
    wext = np.asarray(obs["wrist_camera_extrinsic"][()], dtype=float)
    Pw, v = unproject(wdep, K_w, wext)
    m = v & (wdep * 0.001 > 0.02) & (wdep * 0.001 < 0.35) & (Pw[..., 2] > 0.04)
    Ph = (Pw[m] - p_hand) @ Rm
    # Keep strictly stick points (above palm face z_h > 0.062)
    Ph = Ph[(Ph[:, 2] > 0.062) & (np.linalg.norm(Ph[:, :2], axis=1) < 0.14)]
    return Ph

def extract_front_stick_pts(obs, K_f):
    eef = np.asarray(obs["eef_state"][()], dtype=float)[:3]
    q = np.asarray(obs["eef_state_raw"]["quat"][()], dtype=float)
    p_hand, Rm = hand_frame(eef, q)
    fdep = np.asarray(obs["front_depth"][()], dtype=np.float64).squeeze()
    fext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
    Pw, v = unproject(fdep, K_f, fext)
    m = v & (Pw[..., 2] > 0.035) & (np.linalg.norm(Pw - p_hand, axis=-1) < 0.22)
    Ph = (Pw[m] - p_hand) @ Rm
    # Exclude palm box: palm spans z_h <= 0.060 (actually check palm corner: |y_h| < 0.105, |x_h| < 0.035, z_h <= 0.065)
    # Stick is near center at base (z_h=0.050), so points with z_h > 0.065 are pure stick!
    Ph = Ph[(Ph[:, 2] > 0.065) & (np.linalg.norm(Ph[:, :2], axis=1) < 0.14)]
    return Ph

def fit_cylinder(pts, p_base=np.array([0.0, 0.0, 0.050]), fixed_r=0.008):
    """Fit unit axis u (parameterized by ux, uy, uz=sqrt(1-ux^2-uy^2)) and optional r
    minimizing Huber loss on (dist_to_ray - r). Also return estimated L_stick."""
    if len(pts) < 10:
        return None
    rel = pts - p_base[None, :]

    def resid(params):
        ux, uy = params[0], params[1]
        r = fixed_r if len(params) == 2 else params[2]
        n2 = ux * ux + uy * uy
        if n2 > 0.90:
            return np.full(len(rel), 1.0)
        u = np.array([ux, uy, np.sqrt(1.0 - n2)])
        s = rel @ u
        perp = np.linalg.norm(rel - s[:, None] * u[None, :], axis=1)
        # Only penalize side-wall points (ignore flat tip cap where s is near max)
        return perp - r

    # Initial guess from mean direction
    m = rel.mean(0)
    m /= np.linalg.norm(m)
    x0 = [m[0], m[1]] if fixed_r is not None else [m[0], m[1], 0.008]
    bounds = ([-0.85, -0.85], [0.85, 0.85]) if fixed_r is not None else ([-0.85, -0.85, 0.003], [0.85, 0.85, 0.020])
    res = least_squares(resid, x0, bounds=bounds, loss="soft_l1", f_scale=0.002)
    ux, uy = res.x[0], res.x[1]
    r_fit = fixed_r if fixed_r is not None else res.x[2]
    u = np.array([ux, uy, np.sqrt(max(0.0, 1.0 - ux * ux - uy * uy))])
    s = rel @ u
    perp = np.linalg.norm(rel - s[:, None] * u[None, :], axis=1)
    inliers = np.abs(perp - r_fit) < 0.004
    L = float(np.percentile(s[inliers], 99)) if inliers.sum() >= 5 else float(np.percentile(s, 99))
    rms = float(np.sqrt(np.mean((perp[inliers] - r_fit) ** 2))) if inliers.sum() >= 5 else float(np.sqrt(np.mean((perp - r_fit) ** 2)))
    return u, L, r_fit, rms, int(inliers.sum())

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        ep = f[ep_name]
        meta = json.loads(read_str(ep["setup"]["episode_metadata"][()]))
        K_f = np.asarray(ep["setup"]["front_camera_intrinsic"][()], dtype=float)
        K_w = np.asarray(ep["setup"]["wrist_camera_intrinsic"][()], dtype=float)
        t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        is_demo = np.array([bool(ep[tk]["info"]["is_video_demo"][()]) for tk in t_keys])
        exec_idx = np.where(~is_demo)[0]

        obsm = ep[t_keys[exec_idx[min(100, len(exec_idx)-1)]]]["obs"]
        qm = np.asarray(obsm["eef_state_raw"]["quat"][()], dtype=float)
        Rm_gt = R.from_quat([qm[1], qm[2], qm[3], qm[0]]).as_matrix()
        u_gt = Rm_gt.T @ np.array([0.0, 0.0, -1.0])
        # Compute GT L_stick from eef_z (knowing tip_z = 0.070 and p_base_h = [0,0,0.050])
        eefm = np.asarray(obsm["eef_state"][()], dtype=float)[:3]
        p_hand_m, _ = hand_frame(eefm, qm)
        p_base_w = p_hand_m + Rm_gt @ np.array([0.0, 0.0, 0.050])
        L_gt = p_base_w[2] - 0.070

        print(f"\n==================== {ep_name} ({meta['difficulty']}) ====================")
        print(f"  GT: u={np.round(u_gt, 4).tolist()} (ang={np.rad2deg(np.arccos(u_gt[2])):.2f} deg), L_gt={L_gt:.4f} m")

        obs0 = ep[t_keys[exec_idx[0]]]["obs"]
        pw0 = extract_wrist_stick_pts(obs0, K_w)
        pfm = extract_front_stick_pts(obsm, K_f)
        # Subsample wrist to balance with front when fusing
        rng = np.random.default_rng(0)
        pw0_sub = pw0[rng.choice(len(pw0), min(len(pw0), 200), replace=False)]

        for label, pts, fr in [
            ("wrist_t0 (r=8mm)", pw0, 0.008),
            ("wrist_t0 (free r)", pw0, None),
            ("front_t100 (r=8mm)", pfm, 0.008),
            ("front_t100 (free r)", pfm, None),
            ("fused_w0+fm (r=8mm)", np.vstack([pw0_sub, pfm]), 0.008),
            ("fused_w0+fm (free r)", np.vstack([pw0_sub, pfm]), None),
        ]:
            out = fit_cylinder(pts, fixed_r=fr)
            if out is None:
                print(f"  {label:22s}: FAILED")
                continue
            u, L, rf, rms, nin = out
            err_deg = np.rad2deg(np.arccos(np.clip(np.dot(u, u_gt), -1.0, 1.0)))
            print(f"  {label:22s}: u={np.round(u,4).tolist()} err={err_deg:5.2f} deg | L={L:.4f} (dL={(L-L_gt)*1000:+5.1f}mm) | r={rf*1000:.2f}mm rms={rms*1000:.2f}mm inl={nin}/{len(pts)}")
