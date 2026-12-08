#!/usr/bin/env python3
"""Offline check of the conveyor cube tracker (tasks/plus_conveyor.py) on the released BinFill Plus demonstrations.

Replays a demonstration (tools/videounmask/plus_demo_sim.DemoSim, no simulator start) through the tracker and the
scene parser of the BinFill Plus field (bin, button, board from the first frame). At every oracle grasp (the gripper
command turns to closed) the track nearest the TCP must have the colour the oracle's subgoal names; the board velocity
estimate is printed against the oracle's own target motion.

Usage: demo_conveyor.py <h5> <episode> [--every N]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "videounmask"))

from plus_demo_sim import DemoSim, _s  # noqa: E402
from plus_episode import parse_packet  # noqa: E402


def obs_of(p, step):
    return SimpleNamespace(step=step, p=np.asarray(p["eef"][:3], float), rgb=p["rgb"], depth=p["depth"],
                           extrinsic=p["extrinsic"], wrist=p["wrist"], wrist_depth=p["wrist_depth"],
                           wrist_extrinsic=p["wrist_extrinsic"], wrist_K=p["wrist_intrinsics"], finger=p["finger"],
                           q=p["joints"], cmd_gripper=1.0)


def main():
    h5, ep = sys.argv[1], int(sys.argv[2])
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 50
    sim = DemoSim(h5, ep)
    import perception
    from tasks.binfill_plus import parse_scene
    from tasks.plus_conveyor import ConveyorTracker
    p0 = parse_packet(sim.reset())
    if p0["intrinsics"] is not None:
        perception.K_DEFAULT[:] = p0["intrinsics"]
    scene = parse_scene(obs_of(p0, 0))
    print(f"episode {ep} ({sim.difficulty}) goal {sim.goal!r}")
    print(f"  scene: bin {np.round(scene['bin'], 3).tolist()} top {scene['bin_top']:.3f} ({scene['bin_from']}); button "
          f"{None if scene['button'] is None else np.round(scene['button'], 3).tolist()}; board {scene['board']}")
    tr = ConveyorTracker(exclude=scene["exclude"], board=scene["board"])
    prev_cmd = 1.0
    ok = bad = 0
    grasp_z, lift_done, verify_at, col = None, False, None, None
    from tasks.binfill_plus import BinFillPlusField, carried_colour, wrist_hole
    for k, (s, pk) in enumerate(sim.exec_packets()):
        x = sim.T[sim.nv + s]
        p = parse_packet(pk)
        o = obs_of(p, s)
        cmd = float(x["action/joint_action"][7])
        held = o.finger < 0.035 and cmd < 0
        tr.observe(o, tcp=o.p, held_key=None)
        if s % every == 0:
            cnt = {}
            for t in tr.live():
                cnt[t.colour] = cnt.get(t.colour, 0) + 1
            print(f"  step {s}: v {np.round(tr.v * 1000, 2).tolist()} mm/step, live {cnt}")
        if cmd < 0 <= prev_cmd:
            sg = _s(x["info/simple_subgoal"])
            m = re.search(r"(red|green|blue)", sg)
            want = m.group(1) if m else None
            near = sorted(tr.live(), key=lambda t: np.linalg.norm(tr.pos(t.key) - o.p[:2]))
            n0 = near[0] if near else None
            d0 = np.linalg.norm(tr.pos(n0.key) - o.p[:2]) if n0 else None
            good = n0 is not None and n0.colour == want and d0 < 0.03
            ok += good
            bad += not good
            print(f"  grasp at step {s} ({sg}): tcp {np.round(o.p, 3).tolist()} nearest track "
                  f"{None if n0 is None else (n0.key, n0.colour, round(float(d0), 3), tr.unseen(n0.key))} "
                  f"{'OK' if good else 'WRONG'}")
        if cmd < 0 and o.finger < 0.035 and grasp_z is None and prev_cmd < 0:
            grasp_z = o.p[2]
        if grasp_z is not None and lift_done is False and o.p[2] > grasp_z + 0.05:
            lift_done = True
            col, votes = carried_colour(o)
            print(f"  lift at step {s}: carried colour {col} votes { {c: v for c, v in votes.items() if v} }")
        if cmd > 0 > prev_cmd and grasp_z is not None:
            hole = wrist_hole(o, scene["bin"], scene["bin_top"])
            f = BinFillPlusField({"red": 1}, sim.goal, scene, home=o.p)
            n = f._near_bin(o, "red")
            print(f"  release at step {s}: tcp {np.round(o.p, 3).tolist()} bin estimate {np.round(scene['bin'], 3).tolist()} "
                  f"wrist hole {None if hole is None else np.round(hole, 3).tolist()}")
            verify_at = (s + 12, col)
            grasp_z, lift_done = None, False
        if verify_at is not None and s == verify_at[0]:
            f = BinFillPlusField({verify_at[1] or "red": 1}, sim.goal, scene, home=o.p)
            print(f"  12 steps after the release: {verify_at[1]} cubes near the bin {f._near_bin(o, verify_at[1] or 'red')}")
            verify_at = None
        prev_cmd = cmd
    print(f"  grasps on the named colour: {ok}/{ok + bad}; tracks {len(tr.tracks)}; events {tr.events[:5]}")


if __name__ == "__main__":
    main()
