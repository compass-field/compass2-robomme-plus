"""Unit tests of the single-arm task field: bump shape, chunk test (Eq. 3) and correction (Eq. 4).

The tests need NumPy only:
  python sim/robomme/tests/test_field.py    # or, with pytest installed: python -m pytest sim/robomme/tests
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from field import Bump, Stage, Workspace, chunk_decision, correction_path  # noqa: E402

GOAL = np.array([0.0, 0.10, 0.09])
START = np.array([-0.06, 0.0, 0.52])
SIDE = np.array([0.1, -0.25, 0.05])        # start from which the straight line to the goal crosses the bump


def make_stage():
    """Build a pick stage with one non-target bump between the side start and the goal."""
    bump = Bump("red", np.array([0.05, -0.10, 0.02]), np.array([0.045, 0.045, 0.06]))
    return Stage("pick", GOAL, [0.06] * 3, Workspace(GOAL, 0.07, 0.30), [bump]), bump


def test_bump_is_smooth_and_compact():
    _, bump = make_stage()
    u = np.linspace(0, 3, 3001)
    v = bump.value(bump.centre + np.outer(u, [bump.half[0], 0, 0]))
    assert abs(v[0] - 1.0) < 1e-6 and v[-1] == 0.0
    assert np.all(np.diff(v) <= 1e-9)               # monotone along a ray from the centre
    assert np.abs(np.diff(v)).max() < 5e-3          # no jump


def test_chunk_toward_goal_is_accepted():
    stage, _ = make_stage()
    dec = chunk_decision(stage, START, np.linspace(START, GOAL, 17)[1:])
    assert dec["accept"] and dec["reason"] == "descends potential"


def test_chunk_into_non_target_is_rejected():
    stage, bump = make_stage()
    toward_bump = np.linspace(START, bump.centre + [0, 0, 0.05], 17)[1:]
    assert chunk_decision(stage, START, toward_bump)["reason"] == "enters non-target region"
    through = np.linspace(SIDE, GOAL, 17)[1:]
    assert chunk_decision(stage, SIDE, through)["reason"] == "enters non-target region"


def test_policy_workspace():
    stage, _ = make_stage()
    inside = GOAL + [0.01, 0, 0]
    stays = chunk_decision(stage, inside, np.tile(GOAL - [0, 0, 0.05], (16, 1)))
    assert stays["accept"] and stays["reason"] == "policy workspace"
    leaves = chunk_decision(stage, inside, np.linspace(GOAL, GOAL + [0.2, 0, 0], 16))
    assert not leaves["accept"] and leaves["reason"] == "leaves workspace"


def test_correction_descends_within_budget():
    stage, _ = make_stage()
    path, info = correction_path(stage, START, 16)
    assert info["mode"] == "descent" and info["V_end"] < info["V_start"]
    assert info["travelled"] <= 0.20 + 1e-6
    assert np.abs(np.diff(path, axis=0)).max() <= 0.012 + 1e-6


def test_correction_detours_around_a_blocking_bump():
    stage, _ = make_stage()
    path, info = correction_path(stage, SIDE, 60, budget=1.0)
    assert info["mode"] == "detour"
    assert stage.phi(path).max() < 0.05             # stays below the bump threshold
    assert np.linalg.norm(path[-1] - GOAL) < 0.01




def test_stage_optional_quat():
    q = np.array([0.0, 1.0, 0.0, 0.0])
    s = Stage("orient", np.zeros(3), np.full(3, 0.02), Workspace(np.zeros(3), 0.05, 0.2), [], quat=q, rot_step=0.05)
    assert np.allclose(s.quat, q) and abs(s.rot_step - 0.05) < 1e-9
    print("ok test_stage_optional_quat")

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
