#!/usr/bin/env python3
"""Stress test high visit counts (N=9 figure-8, N=12 fast circle) on original RoboMME via FakePlusSim."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.fake_plus.fake_plus_sim import FakePlusSim
from plus_run import run_plus_episode


class HighNFakeSim(FakePlusSim):
    def __init__(self, task, max_steps, inject, want_n, goal_word):
        super().__init__(task, max_steps=max_steps, inject=inject)
        self.want_n = want_n
        self.goal_word = goal_word

    def reset(self, policy_revision=None, seed=None, episode=0):
        # Override stop_time BEFORE injector builds trajectory!
        if self.env is not None:
            self.env.close()
        from tools.fake_plus.fake_plus_sim import OBS_FLAGS, load_injector_factory
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        self.env.unwrapped.stop_time = self.want_n
        self.goal = f"press the button to stop the cube just as it reaches the target for the {self.goal_word} time"
        self.hist = obs
        self.k = 0
        make = load_injector_factory(self.task)
        self.injector = make(self.env, dict(self.inject_spec), self.log)
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last


OUT = Path("<WORK_DIR>/ana/high_n_test")
cases = [
    ("fig8_n9", 0, {"traj": "figure8", "period": 27, "tight_tol": 0.032}, 9, "ninth"),
    ("circle_n12", 1, {"traj": "circle", "period": 16, "tight_tol": 0.035}, 12, "twelfth"),
    ("ellipse_n7_dim", 2, {"traj": "ellipse", "period": 46, "nearmiss_d": 0.048, "appearance": "dim", "distractors": 2, "tight_tol": 0.035}, 7, "seventh"),
]
for name, ep, spec, n, word in cases:
    print(f"\n=== HIGH-N {name} (N={n}) ===")
    sim = HighNFakeSim("StopCube", 800, spec, n, word)
    rec = run_plus_episode(sim, OUT / name, task="StopCube", reset_kwargs={"episode": ep}, video=False)
    print(f"RESULT {name}: status={rec.get('status')} steps={rec.get('steps')} err={rec.get('error')} "
          f"visits={(rec.get('ledger') or {}).get('visits')}/{n} trig={(rec.get('ledger') or {}).get('press_trigger')}")
