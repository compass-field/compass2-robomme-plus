"""Offline simulator check for Plus-style left-to-right order and 4/5/6 repetitions on original RoboMME.

Wraps FakePlusSim to rewrite original SwingXtimes task_list, max_swings, and goal string consistently
(without editing fake_plus_sim.py) so left-to-right order and 5-6 cycles are verified in SAPIEN physics
before spending any Plus starts.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robomme.robomme_env.utils.subgoal_evaluate_func import (
    is_any_obj_pickup,
    is_button_pressed,
    is_obj_dropped,
    is_obj_pickup,
    is_obj_swing_onto,
    too_many_swings,
)
from plus_run import run_plus_episode
from tools.fake_plus.fake_plus_sim import FakePlusSim

_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


class ReorderedSwingSim(FakePlusSim):
    def __init__(self, first_side: str, num_repeats: int, max_steps: int = 1600, inject: dict | None = None):
        super().__init__("SwingXtimes", max_steps=max_steps, inject=inject)
        self.first_side = first_side
        self.second_side = "right" if first_side == "left" else "left"
        self.num_repeats = int(num_repeats)

    def reset(self, policy_revision=None, seed=None, episode=0):
        pkt = super().reset(policy_revision=policy_revision, seed=seed, episode=episode)
        u = self.env.unwrapped
        u.num_repeats = self.num_repeats
        u.max_swings = self.num_repeats * 2
        t_first = u.target_left if self.first_side == "left" else u.target_right
        t_second = u.target_right if self.first_side == "left" else u.target_left
        col = u.target_color_name

        tasks = [{
            "func": (lambda: is_obj_pickup(u, obj=u.target_cube)),
            "name": f"pick up the {col} cube",
            "demonstration": False,
            "failure_func": lambda: [is_any_obj_pickup(u, u.non_target_cubes), is_button_pressed(u, obj=u.button), too_many_swings(u)],
        }]
        for i in range(self.num_repeats):
            tasks.append({
                "func": (lambda t=t_first: is_obj_swing_onto(u, obj=u.target_cube, target=t, distance_threshold=0.03, z_threshold=0.12)),
                "name": f"move to the top of the {self.first_side}-side target #{i+1}",
                "demonstration": False,
                "failure_func": lambda: [is_any_obj_pickup(u, u.non_target_cubes), is_button_pressed(u, obj=u.button), too_many_swings(u)],
            })
            tasks.append({
                "func": (lambda t=t_second: is_obj_swing_onto(u, obj=u.target_cube, target=t, distance_threshold=0.03, z_threshold=0.12)),
                "name": f"move to the top of the {self.second_side}-side target #{i+1}",
                "demonstration": False,
                "failure_func": lambda: [is_any_obj_pickup(u, u.non_target_cubes), is_button_pressed(u, obj=u.button), too_many_swings(u)],
            })
        tasks.append({
            "func": (lambda: is_obj_dropped(u, obj=u.target_cube)),
            "name": f"put the {col} cube on the table",
            "demonstration": False,
            "failure_func": lambda: [is_any_obj_pickup(u, u.non_target_cubes), is_button_pressed(u, obj=u.button), too_many_swings(u)],
        })
        tasks.append({
            "func": (lambda: is_button_pressed(u, obj=u.button)),
            "name": "press the button",
            "demonstration": False,
            "failure_func": lambda: [is_any_obj_pickup(u, u.non_target_cubes), too_many_swings(u)],
        })
        u.task_list = tasks
        w = _NUM_WORDS.get(self.num_repeats, str(self.num_repeats))
        self.goal = (
            f"pick up the {col} cube, move it to the {self.first_side}-side target and then to the "
            f"{self.second_side}-side target, repeating this {self.first_side}-to-{self.second_side} "
            f"swing motion {w} times, then put down the cube and press the button to stop"
        )
        self.last["task_goal"] = self.goal
        return self.last


def main():
    out_root = Path("<DEV_RUNS_DIR>")
    cases = [
        ("ep0_r2l_x6", 0, "right", 6, {"move_button": [-0.24, 0.18]}),
        ("ep1_l2r_x4_dodge2_spot", 1, "left", 4, {"dodges_per_visit": 2, "move_button": [0.06, 0.0], "dim": 0.5, "spotlights": True, "seed": 11}),
        ("ep2_l2r_x5_dodge4", 2, "left", 5, {"dodges_per_visit": 4, "dodge_dist": 0.065, "move_button": [0.04, 0.11], "seed": 22}),
    ]
    for name, ep, first_side, reps, inj in cases:
        sim = ReorderedSwingSim(first_side, reps, max_steps=1800, inject=inj)
        rec = run_plus_episode(sim, out_root / name, task="SwingXtimes", reset_kwargs={"episode": ep}, video=False)
        print(f"CASE {name}: status={rec.get('status')} steps={rec.get('steps')} err={rec.get('error')} dodges={getattr(sim.injector, 'record', {}).get('dodges_triggered', 0)}")


if __name__ == "__main__":
    main()
