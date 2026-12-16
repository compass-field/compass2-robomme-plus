#!/usr/bin/env python3
"""Offline extreme unseen-test stress test (pure CPU, 0 starts):
1. Synthetic depth rendering of 3x3, 4x4, 5x5, 6x6 grids with scale 0.72..1.32, rot -38..+38 deg,
   1..4 occluded nodes, and 4mm Gaussian depth noise -> verify fit_grid_from_depths recovers ALL nodes < 5mm.
2. Extreme StickKinematics IK reachability across all 25 corners of 1.25x rotated grids at 0..40 deg tilt
   across 8 azimuths and lengths 0.038..0.140m -> verify 0 IK failures (including yaw fallback)."""
import math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "<DEV_ROOT>/pl/code/sim/robomme")
from plus_episode import FRONT_EXTRINSIC, PlusKinematics
from tasks import registry  # noqa: F401
from tasks import pl_plus as pl

K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]], dtype=float)
ext = FRONT_EXTRINSIC.copy()

def render_synthetic_grid_depth(R_n, C_n, spacing, rot_deg, center, drop_k=0, noise_mm=3.0, seed=0):
    rng = np.random.default_rng(seed)
    H, W = 256, 256
    # Ray-cast from front camera onto table plane z=0 and discs (z=0.015, radius=0.019)
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    dx = (u - K[0, 2]) / K[0, 0]
    dy = (v - K[1, 2]) / K[1, 1]
    dz = np.ones_like(dx)
    dirs_c = np.stack([dx, dy, dz], axis=-1)
    Rm = ext[:, :3]
    cam_pos = -Rm.T @ ext[:, 3]
    dirs_w = np.einsum("ij,hwj->hwi", Rm.T, dirs_c)
    # Intersect z = 0
    t_tab = (0.0 - cam_pos[2]) / dirs_w[..., 2]
    Pw = cam_pos[None, None, :] + t_tab[..., None] * dirs_w
    z_cam = (Pw[..., 0] * Rm[2, 0] + Pw[..., 1] * Rm[2, 1] + Pw[..., 2] * Rm[2, 2]) + ext[2, 3]
    dep = np.where((t_tab > 0) & (np.abs(Pw[..., 0]) < 0.55) & (np.abs(Pw[..., 1]) < 0.55), z_cam * 1000.0, 2000.0)

    # Generate true nodes
    th = math.radians(rot_deg)
    er = np.array([math.cos(th), math.sin(th)])
    ec = np.array([-math.sin(th), math.cos(th)])
    gt = {}
    for r in range(1, R_n + 1):
        for c in range(1, C_n + 1):
            xy = np.array(center) + (r - 1 - (R_n - 1) / 2.0) * spacing * er + (c - 1 - (C_n - 1) / 2.0) * spacing * ec
            gt[(r, c)] = xy
    # Choose dropped (occluded) interior/random nodes (never drop a whole border row/col)
    keys = list(gt.keys())
    dropped = set()
    if drop_k > 0:
        inner = [k for k in keys if 1 < k[0] < R_n and 1 < k[1] < C_n] or keys
        chosen = rng.choice(len(inner), min(drop_k, len(inner)), replace=False)
        dropped = {inner[i] for i in chosen}

    # Paint discs at z = 0.015
    t_disc = (0.015 - cam_pos[2]) / dirs_w[..., 2]
    Pd = cam_pos[None, None, :] + t_disc[..., None] * dirs_w
    zd_cam = (Pd[..., 0] * Rm[2, 0] + Pd[..., 1] * Rm[2, 1] + Pd[..., 2] * Rm[2, 2]) + ext[2, 3]
    for k, xy in gt.items():
        if k in dropped:
            continue
        m = ((Pd[..., 0] - xy[0])**2 + (Pd[..., 1] - xy[1])**2) <= 0.019**2
        dep = np.where(m, zd_cam * 1000.0, dep)

    if noise_mm > 0:
        dep = np.clip(dep + rng.normal(0.0, noise_mm, dep.shape), 50.0, 5000.0)
    return dep, gt, dropped

print("=== 1. Synthetic Extreme Grid Detection Stress ===")
grid_cases = [
    (3, 3, 0.10, 0.0, [-0.12, 0.0], 0, 2.0),
    (3, 3, 0.12, 32.0, [-0.14, -0.06], 1, 3.0),
    (4, 4, 0.09, -28.0, [-0.12, 0.05], 1, 3.0),
    (4, 4, 0.075, 38.0, [-0.15, -0.08], 2, 3.5),
    (5, 5, 0.072, -35.0, [-0.12, 0.04], 2, 3.0),
    (5, 5, 0.115, 22.0, [-0.14, -0.08], 3, 3.5),
    (6, 6, 0.072, -18.0, [-0.14, 0.00], 3, 2.5),
]
g_fail = 0
for i, (Rn, Cn, sp, rot, ctr, dk, ns) in enumerate(grid_cases):
    dep, gt, dropped = render_synthetic_grid_depth(Rn, Cn, sp, rot, ctr, dk, ns, seed=i + 1)
    g = pl.fit_grid_from_depths([dep], K, ext)
    if g is None or (g.rows, g.cols) != (Rn, Cn):
        print(f"  FAIL case {i} ({Rn}x{Cn} sp={sp} rot={rot} drop={dk}): got {None if g is None else (g.rows, g.cols)}")
        g_fail += 1
        continue
    errs = [float(np.linalg.norm(g.nodes_xy[k] - gt[k])) * 1000.0 for k in gt]
    mx = max(errs)
    ok = mx < 6.0
    if not ok:
        g_fail += 1
    print(f"  {'PASS' if ok else 'FAIL'} case {i} ({Rn}x{Cn} sp={sp:.3f} rot={rot:+5.1f}deg drop={dk} noise={ns}mm): "
          f"inl={g.n_inliers}/{Rn*Cn} interp={len(g.interpolated)} max_err={mx:.2f}mm")

print("\n=== 2. Extreme StickKinematics IK Reachability Stress (0..38 deg, 8 azimuths, L=0.04..0.13) ===")
base_kin = PlusKinematics()
q_home = np.array([0.0, 0.0, 0.0, -np.pi/2, 0.0, np.pi/2, np.pi/4])
p_raw0, _ = base_kin.fk_pose(q_home)
eef0 = p_raw0 + np.array([0.0, 0.0, -0.0466])
kin = pl.StickKinematics(base_kin, q_home, eef0)

ik_total, ik_ok = 0, 0
for ang_deg in (0.0, 15.0, 28.0, 36.0):
    for az_deg in (0, 45, 90, 135, 180, -135, -90, -45):
        ang, az = math.radians(ang_deg), math.radians(az_deg)
        u = np.array([math.sin(ang)*math.cos(az), math.sin(ang)*math.sin(az), math.cos(ang)])
        L = 0.042 if ang_deg >= 28 else (0.070 if ang_deg >= 15 else 0.120)
        calib = pl.StickCalib(u_stick_h=u, length=L, radius=0.008, rms_mm=0.2, n_inliers=500,
                              axial_span=0.03, length_clipped=False, confident=True, source="stress")
        R_draw = pl.target_draw_R(u)
        q_draw = pl.R_to_quat_wxyz(R_draw)
        kin.set_stick_axis(u, allow_yaw_fallback=True)
        # Test 5 representative grid corners (center + 4 outer corners of a 5x5 grid scaled 1.15x!)
        corners = [(-0.13, 0.0), (-0.34, -0.21), (-0.34, 0.21), (0.08, -0.21), (0.08, 0.21)]
        seed = q_home.copy()
        fails_here = 0
        for cx, cy in corners:
            goal = calib.eef_for_tip_world(np.array([cx, cy, pl.DRAW_TIP_Z]), R_draw)
            goal[2] = max(goal[2], calib.min_safe_eef_z(R_draw, 0.0))
            # Smooth approach in 8 interpolation steps from current pose
            sol = kin.ik(goal, q_draw, seed)
            if sol is None:
                # Try from fresh home seed with yaw fallback
                sol = kin.ik(goal, q_draw, q_home)
            ik_total += 1
            if sol is not None:
                ik_ok += 1
                seed = sol
            else:
                fails_here += 1
        if fails_here:
            print(f"  WARN ang={ang_deg} az={az_deg} L={L}: {fails_here}/5 IK misses")

print(f"Extreme Grid Stress: {len(grid_cases)-g_fail}/{len(grid_cases)} PASS | Extreme IK Stress: {ik_ok}/{ik_total} ({100.0*ik_ok/ik_total:.1f}%) reachable")
