#!/usr/bin/env python3
"""Offline check of the VideoUnmask Plus evidence on the released demonstrations (no simulator, no model call):
cube inventory over the video, container tops at the end, binding, the bound cube under the TCP at each oracle
grasp, container motion. Writes sheets into <out>/ep<k>/.

Usage: demo_evidence.py <h5> <out> [episodes]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "videounmaskswap"))
sys.path.insert(0, str(HERE))

from plus_episode import parse_packet, write_layout_dump  # noqa: E402
from plus_demo_sim import DemoSim  # noqa: E402
import plus_video as pv  # noqa: E402
import vu_video as vv  # noqa: E402
from tasks.videounmaskswap_plus import pillars  # noqa: E402


def main():
    h5, out = sys.argv[1], Path(sys.argv[2])
    eps = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    from plus_run_vus import fetch_video
    for e in eps:
        sim = DemoSim(h5, e)
        d = out / f"ep{e}"
        d.mkdir(parents=True, exist_ok=True)
        p0 = parse_packet(sim.reset())
        vid, _ = fetch_video(sim, log=print)
        write_layout_dump(d / "dump", vid, p0, sim.goal, task="VideoUnmask")
        regions = json.loads((d / "dump" / "regions.json").read_text())
        occ = [(c, r) for c, r, _ in pillars(regions)]
        print(f"== ep{e} {sim.difficulty}: {sim.goal}\n video {len(vid)} frames; pillars {[(np.round(c, 3).tolist(), round(r, 3)) for c, r in occ]}")
        ntops = [len(vv.containers(vid, [t], occ)) for t in range(0, len(vid), 4)]
        print(" containers per frame (every 4th):", ntops)
        cubes = vv.inventory(vid, occ)
        print(pv.describe_inventory(cubes))
        for c in cubes:
            print(f"   {c['id']}: frames {c['first']}-{c['last']} ({c['n_frames']}), best {c['best_cam']} t{c['best_t']}")
        n = len(vid)
        tops = vv.containers(vid, list(range(n - 6, n)), occ)
        # also the first control frame (high watch pose; wrist sees the whole table)
        tops0 = vv.containers([p0], [0], occ)
        print(f" containers at the video end: {len(tops)}; at the first control frame: {len(tops0)}")
        b = vv.bind(cubes, tops0)
        col = {c["id"]: c["colour"] for c in cubes}
        print(" binding (first control frame):", {k: (col[k], np.round(tops0[j]["xy"], 3).tolist()) for k, j in b.items()},
              "unbound cubes", [c["id"] for c in cubes if c["id"] not in b])
        cls = vv.classify(vid, cubes, tops0, occ)
        for j, c in enumerate(cls):
            print(f"   container {j}: {c}")
        # oracle grasps
        prev_f, grasps = 0.04, []
        cont_xy = {j: np.asarray(t["xy"]) for j, t in enumerate(tops0)}
        inv = {j: k for k, j in b.items()}
        for s, pk in sim.exec_packets():
            p = parse_packet(pk)
            tcp = np.asarray(p["eef"], float)[:3]
            f = p["finger"]
            if prev_f > 0.035 and f < 0.035 and tcp[2] < 0.1:
                dd = sorted((float(np.linalg.norm(xy - tcp[:2])), j) for j, xy in cont_xy.items())
                j = dd[0][1]
                k = inv.get(j)
                grasps.append((s, tcp.round(3).tolist(), j, round(dd[0][0], 3), k, col.get(k, "empty")))
            prev_f = f
        orc = [o for o in sim.oracle() if o[1].startswith("pick")]
        for (s, tcp, j, dist, k, c), o in zip(grasps, orc):
            print(f"  grasp step {s} tcp {tcp}: container {j} (d {dist}) -> cube {k} {c} | oracle: {o[1]}")
        pv.inventory_sheet(vid, n - 1, cubes).save(d / "inventory_end.png")
        (d / "evidence.json").write_text(json.dumps({"cubes": cubes, "grasps": grasps, "tops0": [t["xy"] for t in tops0]}, indent=1, default=str))


if __name__ == "__main__":
    main()
