#!/usr/bin/env python3
"""Offline check of the static container tracker on the demonstrations' executions (DemoSim replay, no model call):
the tracked identity under the TCP at every oracle grasp, and the largest drift of any track. Usage: demo_track.py <h5> [eps]"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "videounmaskswap"))
sys.path.insert(0, str(HERE))

from plus_episode import parse_packet, write_layout_dump  # noqa: E402
from plus_demo_sim import DemoSim  # noqa: E402
from plus_run_vus import fetch_video  # noqa: E402
import vu_video as vv  # noqa: E402
from tasks.videounmaskswap_plus import pillars  # noqa: E402


def main():
    h5 = sys.argv[1]
    eps = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    import tempfile
    for e in eps:
        sim = DemoSim(h5, e)
        p0 = parse_packet(sim.reset())
        vid, _ = fetch_video(sim, log=lambda m: None)
        d = Path(tempfile.mkdtemp())
        write_layout_dump(d, vid, p0, sim.goal, task="VideoUnmask")
        import json
        occ = [(c, r) for c, r, _ in pillars(json.loads((d / "regions.json").read_text()))]
        cubes = vv.inventory(vid, occ)
        classes = vv.classify(vid, cubes, vv.final_containers(vid, p0, occ), occ)
        tr = vv.static_tracker(classes, occ)
        col = {c["id"]: c["colour"] for c in cubes}
        start = {t.key: t.pos.copy() for t in tr.tracks}
        prev_f, out = 0.04, []
        from types import SimpleNamespace
        for s, pk in sim.exec_packets():
            p = parse_packet(pk)
            o = SimpleNamespace(step=s, depth=p["depth"], extrinsic=p["extrinsic"], wrist_depth=p["wrist_depth"],
                                wrist_extrinsic=p["wrist_extrinsic"], wrist_K=p["wrist_intrinsics"])
            tcp = np.asarray(p["eef"], float)[:3]
            tr.observe(o, tcp=tcp)
            f = p["finger"]
            if prev_f > 0.035 and f < 0.035 and tcp[2] < 0.1:
                dd = sorted((float(np.linalg.norm(t.pos - tcp[:2])), str(t.key)) for t in tr.tracks)
                k = dd[0][1]
                out.append(f"step {s}: {k} ({col.get(int(k), 'empty') if k.isdigit() else k}) d {dd[0][0]:.3f}")
            prev_f = f
            if s % 50 == 0:
                mm = {str(t.key): t.miss for t in tr.tracks if t.miss}
                if mm:
                    print(f"   step {s} misses {mm}")
        drift = max(float(np.linalg.norm(t.pos - start[t.key])) for t in tr.tracks)
        print(f"ep{e}: grasps {out}; max drift {drift:.4f} m; events {tr.events}")


if __name__ == "__main__":
    main()
