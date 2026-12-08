#!/usr/bin/env python3
"""Offline check of the VideoRepick Plus object tracker on the released Plus demonstrations (no simulator start).

Replays a demonstration (tools/videounmask/plus_demo_sim.DemoSim): the evidence tool tracks the video and names the
picked object; the tracker then continues over the execution frames, where the oracle grasps the correct object
twice. At every oracle grasp the tracker's object nearest the TCP must be the video's picked object.

Usage: demo_track.py <h5> <episode> [out dir]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "videounmask"))

import plus_vr_video as pv  # noqa: E402
from plus_demo_sim import DemoSim  # noqa: E402
from plus_episode import parse_packet  # noqa: E402


def main():
    h5, ep = sys.argv[1], int(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    sim = DemoSim(h5, ep)
    import perception
    sys.path.insert(0, str(HERE.parents[1]))
    from plus_run_vus import fetch_video
    reply = sim.reset()
    p0 = parse_packet(reply)
    if p0["intrinsics"] is not None:
        perception.K_DEFAULT[:] = p0["intrinsics"]
    t = time.time()
    vid, _ = fetch_video(sim, log=print)
    exc, buttons, pillars = pv.scene_exclusions(vid[0])
    print(f"episode {ep} ({sim.difficulty}): video {len(vid)} frames; buttons {[np.round(b[0], 3).tolist() for b in buttons]} "
          f"pillars {[(np.round(q[0], 3).tolist(), round(q[1], 3)) for q in pillars]}")
    msgs = []
    tr, picked, rec, snaps = pv.track_video(vid, exc, log=lambda m: msgs.append(m), keep_every=10)
    print(f"  video tracked in {time.time() - t:.1f} s: picked {picked} {rec}; {len(tr.tracks)} tracks; "
          f"merges {tr.merges[:8]}; dets per frame median {np.median(tr.n_dets):.0f}")
    for m in msgs:
        if "merged" in m or "re-acquired" in m:
            pass
    print(f"  re-acquisitions {sum('re-acquired' in m for m in msgs)}; merges {sum('merged' in m for m in msgs)}")
    # execution frames
    held, prev = False, None
    k = 0
    grasps = []
    from types import SimpleNamespace
    o = p0
    while True:
        f = {"rgb": o["rgb"], "wrist": o["wrist"], "depth": o["depth"], "wrist_depth": o["wrist_depth"],
             "extrinsic": o["extrinsic"], "wrist_extrinsic": o["wrist_extrinsic"], "wrist_intrinsics": o["wrist_intrinsics"]}
        tcp = np.asarray(o["eef"], float)[:3]
        fing = float(o["finger"])
        tr.observe(pv.step_obs(f, k), tcp=tcp, held_key=picked if held else None)
        if not held and tcp[2] < pv.GRASP_Z and pv.HOLD[0] < fing < pv.HOLD[1] and prev is not None and abs(fing - prev) < pv.STILL:
            key, d = tr.nearest(tcp[:2])
            dt = float(np.linalg.norm(tr.pos(picked) - tcp[:2]))
            grasps.append({"step": k, "nearest": key, "d": round(d, 3), "target_d": round(dt, 3), "ok": key == picked,
                           "cands": sorted(map(str, tr.by_key[picked].ident))})
            print(f"  exec step {k}: oracle grasp at {np.round(tcp, 3).tolist()}: nearest object {key} ({d:.3f}), "
                  f"picked object {picked} at {dt:.3f} m -> {'OK' if key == picked else 'WRONG'}")
            held = True
            tr.set_held(picked, True, tcp[:2])
        elif held and fing > pv.OPEN:
            tr.set_held(picked, False, tcp[:2], step=k)
            held = False
        prev = fing
        if sim.k >= len(sim.T) - 1:
            break
        o = parse_packet(sim.step(np.zeros(8)))
        k += 1
    print(f"  execution: {k} steps; merges total {len(tr.merges)}; motion last at {tr.last_motion}")
    res = {"episode": ep, "picked": picked, "video_pick": rec, "grasps": grasps, "merges": tr.merges,
           "ok": bool(grasps) and all(g["ok"] for g in grasps)}
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"demo{ep}.json").write_text(json.dumps(res, indent=1, default=str))
        (out / f"demo{ep}_log.txt").write_text("\n".join(msgs) + "\n")
    print("RESULT", json.dumps({k: res[k] for k in ("episode", "picked", "ok")}))


if __name__ == "__main__":
    main()
