#!/usr/bin/env python3
"""Offline check of the PickXtimes Plus perception on the released Plus demonstrations (no simulator start).

Replays a demonstration (tools/videounmask/plus_demo_sim.DemoSim) through the same observation view the field uses and
runs the disk tracker (tasks/plus_target.py) and the cube detector every step. Reports:
  - the disk's motion segments (moving / still) and speeds;
  - prediction error of the disk centre LEAD steps ahead while it moves;
  - at every oracle release: disk centre vs the cube's detected position after it lands (must be < 2 cm);
  - at every oracle grasp: the target-colour cube detection vs the TCP.
Exceptions are counted (must be 0).

Usage: demo_px.py <h5> <episode> [--every N] [--crop]   (--crop: hide random image parts, robustness check)
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "videounmask"))
sys.path.insert(0, str(HERE.parent / "videorepick"))

from plus_demo_sim import DemoSim  # noqa: E402
from plus_episode import parse_packet  # noqa: E402

LEAD = 4


def main():
    h5, ep = sys.argv[1], int(sys.argv[2])
    crop = "--crop" in sys.argv
    import perception
    from plus_vr_video import step_obs
    from tasks.plus_target import DiskTracker
    from tasks.pickxtimes_plus import cube_hue, detect_cubes, parse_task, find_button
    sim = DemoSim(h5, ep)
    p0 = parse_packet(sim.reset())
    if p0["intrinsics"] is not None:
        perception.K_DEFAULT[:] = p0["intrinsics"]
    n, colour = parse_task(sim.goal)
    hue = cube_hue(colour)
    rng = np.random.default_rng(ep)
    f0 = {k: p0.get(k) for k in ("rgb", "wrist", "depth", "wrist_depth", "extrinsic", "wrist_extrinsic", "wrist_intrinsics")}
    button = find_button(step_obs(f0, 0))
    print(f"episode {ep} ({sim.difficulty}) N={n} colour={colour} hue={hue} button={None if button is None else np.round(button, 3).tolist()}")
    tr = DiskTracker()
    exc = 0
    preds = {}
    perr = []
    held, prev_f = False, None
    rel = None
    k = 0
    o = p0
    seg = None
    t_tr = []
    while True:
        f = {kk: o.get(kk) for kk in ("rgb", "wrist", "depth", "wrist_depth", "extrinsic", "wrist_extrinsic", "wrist_intrinsics")}
        if crop and rng.random() < 0.3:
            for cam in ("rgb", "wrist"):
                im = np.array(f[cam])
                u, v = rng.integers(0, 200, 2)
                im[v:v + 60, u:u + 60] = 128
                f[cam] = im
        so = step_obs(f, k)
        tcp = np.asarray(o["eef"], float)[:3]
        fing = float(o["finger"])
        try:
            t0 = time.time()
            tr.observe(so)
            t_tr.append(time.time() - t0)
            cubes = detect_cubes(so, hue, button)
        except Exception:
            exc += 1
            traceback.print_exc()
            cubes = []
        if tr.xy is not None:
            if k in preds and tr.speed() > 0.002 and tr.unseen() == 0:
                perr.append(float(np.linalg.norm(preds[k] - tr.xy)))
            preds[k + LEAD] = tr.ahead(LEAD)
            mv = tr.speed() > 0.0015
            if seg is None or seg[0] != mv:
                if seg is not None and k - seg[1] >= 6:
                    print(f"  {'moving' if seg[0] else 'still '} {seg[1]:5d}-{k - 1:5d} max speed {seg[2]*1000:.1f} mm/step "
                          f"xy {np.round(seg[3], 3).tolist()} -> {np.round(tr.xy, 3).tolist()}")
                seg = [mv, k, 0.0, tr.xy.copy()]
            seg[2] = max(seg[2], tr.speed())
        # oracle events
        if not held and tcp[2] < 0.03 and fing < 0.03 and prev_f is not None and abs(fing - prev_f) < 0.0005:
            held = True
            c = min(cubes, key=lambda c: np.linalg.norm(c["xy"] - tcp[:2])) if cubes else None
            print(f"  step {k}: grasp TCP {np.round(tcp, 3).tolist()}; cube det "
                  f"{None if c is None else np.round(c['xy'], 3).tolist()} "
                  f"(d {np.nan if c is None else np.linalg.norm(c['xy'] - tcp[:2]):.3f}); {len(cubes)} det")
        elif held and fing > 0.036:
            held = False
            rel = k + 12
            spd = tr.speed()
            print(f"  step {k}: release TCP {np.round(tcp, 3).tolist()}; disk {np.round(tr.xy, 3).tolist() if tr.xy is not None else None} "
                  f"speed {spd*1000:.1f} mm/step unseen {tr.unseen()}")
        if rel is not None and k == rel:
            c = min(cubes, key=lambda c: np.linalg.norm(c["xy"] - tr.xy)) if (cubes and tr.xy is not None) else None
            print(f"  step {k}: landed cube {None if c is None else np.round(c['xy'], 3).tolist()}; disk "
                  f"{np.round(tr.xy, 3).tolist() if tr.xy is not None else None} still for {tr.still_for()} -> "
                  f"offset {np.nan if c is None else np.linalg.norm(c['xy'] - tr.xy):.3f}")
            rel = None
        prev_f = fing
        if sim.k >= len(sim.T) - 1:
            break
        o = parse_packet(sim.step(np.zeros(8)))
        k += 1
    pe = np.array(perr) if perr else np.zeros(1)
    print(f"  prediction error {LEAD} steps ahead while moving: median {np.median(pe)*1000:.1f} mm p90 "
          f"{np.percentile(pe, 90)*1000:.1f} mm max {pe.max()*1000:.1f} mm (n {len(perr)}); tracker "
          f"{np.mean(t_tr)*1000:.0f} ms/step; observations {tr.n_obs}/{k + 1}; exceptions {exc}")


if __name__ == "__main__":
    main()
