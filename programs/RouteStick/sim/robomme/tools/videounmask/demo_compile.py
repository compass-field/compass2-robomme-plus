#!/usr/bin/env python3
"""Offline check: evidence + compile (one model call each) of plus_run_vu on the released demonstrations (DemoSim
replay, no simulator start). Control is skipped (max_steps 0). Usage: demo_compile.py <h5> <out> [episodes]"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from plus_demo_sim import DemoSim  # noqa: E402
from plus_run_vu import run_plus_episode  # noqa: E402


class NoPolicy:
    def infer(self, *a, **k):
        raise RuntimeError("no policy in the offline compile check")


def main():
    h5, out = sys.argv[1], Path(sys.argv[2])
    eps = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    for e in eps:
        sim = DemoSim(h5, e)
        rec = run_plus_episode(sim, out / f"ep{e}", reset_kwargs={}, client=NoPolicy(), video=False, max_steps=0)
        c = rec.get("compiled") or {}
        print(f"ep{e} {sim.difficulty}: targets {c.get('targets')} first {c.get('crosscheck', {}).get('first', {}).get('targets')} "
              f"mechanical {c.get('crosscheck', {}).get('mechanical')} issues {c.get('crosscheck', {}).get('issues')} "
              f"calls {rec.get('compile_calls')} error {rec.get('error')}", flush=True)


if __name__ == "__main__":
    main()
