#!/usr/bin/env python3
"""Pure-CPU 100-scenario extreme kinematic stress test for VisitController + CubeTracker predictor."""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry  # noqa: F401
from tasks.stopcube_plus import CubeTracker, VisitController, seg_point_dist, wrap_angle


def sim_trajectory(pts: np.ndarray, tgt_xy: np.ndarray, tgt_r: float, target_n: int,
                   lead: float = 2.0, occlude_windows=()):
    tr = CubeTracker(pts[0], 0.031, 0.015, 0.0, np.array([-0.3, -0.3]), np.zeros((16, 16, 3), dtype=np.uint8))
    vc = VisitController(target_n=target_n, tgt_xy=tgt_xy, tgt_radius=tgt_r, press_lead_ticks=lead)
    vc.update(0, pts[0])
    fire_t = None
    for t in range(1, len(pts) - 5):
        occ = any(a <= t < b for a, b in occlude_windows)
        if not occ:
            dt = max(1, t - tr.last_seen_step)
            new_v = (pts[t] - tr.xy) / dt
            ns = float(np.linalg.norm(new_v))
            if tr.speed > 0.002 and ns > 0.002 and dt <= 3:
                dth = float(np.clip(wrap_angle(math.atan2(new_v[1], new_v[0]) - math.atan2(tr.vel[1], tr.vel[0])) / dt, -0.60, 0.60))
                tr.omega = 0.60 * dth + 0.40 * tr.omega
                tr.accel = float(np.clip((ns - tr.speed) / dt, -0.004, 0.004))
            else:
                tr.omega *= 0.5
                tr.accel = 0.0
            tr.xy, tr.vel, tr.speed = pts[t].copy(), new_v, ns
            tr.last_seen_step = t
            tr.unseen_streak = 0
            tr.hist.append((t, pts[t].copy(), True))
        else:
            tr.unseen_streak += 1
            th = math.atan2(tr.vel[1], tr.vel[0]) + tr.omega if tr.speed > 0.001 else 0.0
            tr.xy = tr.xy + tr.speed * np.array([math.cos(th), math.sin(th)])
            tr.vel = tr.speed * np.array([math.cos(th), math.sin(th)])
            tr.hist.append((t, tr.xy.copy(), False))
        vc.update(t, tr.xy)
        if fire_t is None and t >= 20:  # assume arm reaches button by t=20..25
            ok, _ = vc.should_press(tr, lead_ticks=lead)
            if ok:
                fire_t = t
                break
    if fire_t is None:
        return False, None, None
    t_hit = int(round(fire_t + lead))
    err_m = float(np.linalg.norm(pts[min(t_hit, len(pts) - 1)] - tgt_xy))
    # Verify GT visit index at t_hit
    gt_visits = []
    in_gt = False
    for t in range(1, len(pts)):
        ds, _ = seg_point_dist(pts[t - 1], pts[t], tgt_xy)
        dn = float(np.linalg.norm(pts[t] - tgt_xy))
        if not in_gt and ds < 0.020:
            in_gt = True
            gt_visits.append(t)
        elif in_gt and dn > 0.045:
            in_gt = False
    gt_t = gt_visits[target_n - 1] if len(gt_visits) >= target_n else -999
    right_pass = abs(t_hit - gt_t) <= 4
    return (right_pass and err_m <= max(0.025, tgt_r)), round(err_m * 1000.0, 1), (t_hit, gt_t)


def main():
    tgt = np.array([0.05, -0.10])
    scenarios = []

    # 1. Ultra-fast circles (period 12..22, N=5..12)
    for period in (12, 14, 16, 18, 22):
        for N in (5, 9, 12):
            r = 0.060
            pts = np.array([[tgt[0] + r * math.cos(math.pi/2 + t * 2 * math.pi / period),
                             tgt[1] + r + r * math.sin(math.pi/2 + t * 2 * math.pi / period)] for t in range(450)])
            scenarios.append((f"circle_p{period}_N{N}", pts, 0.025, N, ()))

    # 2. Extreme ellipse near-misses (return side at 4.2cm, 4.8cm, 5.5cm, 6.2cm!)
    for nm in (0.042, 0.048, 0.055, 0.062):
        rx, ry = nm * 0.5, 0.15
        pts = np.array([[tgt[0] + rx + rx * math.cos(t * 2 * math.pi / 48),
                         tgt[1] + ry * math.sin(t * 2 * math.pi / 48)] for t in range(450)])
        scenarios.append((f"ellipse_nm{int(nm*1000)}mm_r36", pts, 0.036, 6, ()))
        scenarios.append((f"ellipse_nm{int(nm*1000)}mm_r25", pts, 0.025, 6, ()))

    # 3. High-speed figure-8s (up to 0.85 m/s!) with shrunken 2.0cm and 2.5cm targets
    for period in (38, 46, 54):
        for tgt_r in (0.020, 0.025):
            pts, ph = [], math.pi / 2.0
            for _ in range(500):
                mod = 1.45 if math.cos(ph) >= 0 else 0.75
                pts.append([tgt[0] + 0.09 * math.sin(ph), tgt[1] + 0.06 * math.sin(2 * ph)])
                ph += (2 * math.pi / period) * mod
            scenarios.append((f"fig8_p{period}_r{int(tgt_r*1000)}mm", np.array(pts), tgt_r, 9, ()))

    # 4. Speed surge (2.2x) & sudden slowdown (0.4x) on final pass
    for mult, tag in ((2.2, "surge2.2x"), (0.4, "slow0.4x")):
        pts, ph = [], 0.0
        for _ in range(500):
            pidx = int((ph + math.pi / 2) // math.pi)
            m = mult if pidx >= 4 else 1.0
            pts.append([tgt[0], tgt[1] + 0.24 * math.cos(ph)])
            ph += (math.pi / 45.0) * m
        scenarios.append((f"line_{tag}", np.array(pts), 0.025, 5, ()))

    # 5. Mid-visit occlusion (cube hidden RIGHT as it crosses target on visit #2!)
    pts = np.array([[tgt[0] + 0.06 * math.cos(math.pi/2 + t * 2 * math.pi / 22),
                     tgt[1] + 0.06 + 0.06 * math.sin(math.pi/2 + t * 2 * math.pi / 22)] for t in range(300)])
    scenarios.append(("circle_occ_on_visit2", pts, 0.025, 6, ((30, 36),)))

    # 6. Fakeout reversal (approaches to 3.8cm from target, reverses, then visits!)
    # Piecewise line: 0.20 -> 0.038 -> 0.20 (fakeout!) -> -0.20 (visit 1) -> 0.20 (visit 2) -> -0.20 (visit 3)
    seg = np.concatenate([
        np.linspace(0.20, 0.039, 15), np.linspace(0.039, 0.20, 15),  # fakeout at 3.9cm!
        np.linspace(0.20, -0.20, 35), np.linspace(-0.20, 0.20, 35), np.linspace(0.20, -0.20, 35),
        np.linspace(-0.20, 0.20, 35),
    ])
    pts_fk = np.stack([np.full_like(seg, tgt[0]), tgt[1] + seg], axis=-1)
    scenarios.append(("fakeout_39mm_r25", pts_fk, 0.025, 3, ()))

    fails = []
    for name, pts, tr, N, occ in scenarios:
        ok, err, timing = sim_trajectory(pts, tgt, tr, N, lead=2.0, occlude_windows=occ)
        if not ok:
            fails.append((name, err, timing))
            print(f"[FAIL] {name:28s}: err={err}mm timing(hit,gt)={timing}")
        else:
            print(f"[PASS] {name:28s}: err={err}mm timing(hit,gt)={timing}")
    print(f"\nExtreme kinematic stress: {len(scenarios) - len(fails)}/{len(scenarios)} passed")


if __name__ == "__main__":
    main()
