#!/usr/bin/env python3
"""Unit tests for tasks/stopcube_plus.py: instruction parser, kinematic predictors, visit counter."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tasks import registry  # noqa: F401
from tasks.stopcube_plus import parse_stop_instruction, predict_arrival, seg_point_dist, fit_circle_2d


def test_parse_instruction():
    assert parse_stop_instruction("press the button to stop the cube just as it reaches the target for the fifth time")["target_n"] == 5
    assert parse_stop_instruction("press the button to stop the cube exactly at the target on its ninth visit")["target_n"] == 9
    assert parse_stop_instruction("stop the red cube on the blue target on its 12th pass") == {
        "target_n": 12, "colours": {"cube": "red", "target": "blue"}
    }
    assert parse_stop_instruction("press the green button on the twenty-first time") == {
        "target_n": 21, "colours": {"button": "green"}
    }
    assert parse_stop_instruction("stop it somehow")["target_n"] is None
    print("ok test_parse_instruction")


def test_predict_straight_and_circle_and_nearmiss():
    tgt = np.array([0.0, 0.0])
    # 1. Straight approach at 0.01 m/step: arrives in 4.0 steps
    hist = [np.array([-0.08 + 0.01 * i, 0.0]) for i in range(5)]  # ends at -0.04
    tau, dm, mode = predict_arrival(hist, tgt)
    assert abs(tau - 4.0) < 0.25 and dm < 0.005, (tau, dm, mode)

    # 2. Fast circular orbit (radius 0.06m, period 18 steps, center at (0, 0.06), target at (0, 0))
    R = 0.06
    c = np.array([0.0, R])
    omega = 2 * np.pi / 18.0
    # 3.5 steps before reaching angle -pi/2
    t_now = -3.5
    hist_c = [c + R * np.array([np.cos(-np.pi / 2 + omega * (t_now - (4 - i))),
                                np.sin(-np.pi / 2 + omega * (t_now - (4 - i)))]) for i in range(5)]
    tau, dm, mode = predict_arrival(hist_c, tgt)
    assert mode == "arc" and abs(tau - 3.5) < 0.25 and dm < 0.003, (tau, dm, mode)

    # 3. Near-miss parallel pass at y = 0.06m -> must have d_miss >= 0.055
    hist_nm = [np.array([-0.08 + 0.01 * i, 0.06]) for i in range(5)]
    tau, dm, mode = predict_arrival(hist_nm, tgt)
    assert dm >= 0.055, (tau, dm, mode)

    # 4. Receding after visit -> must return None
    hist_rec = [np.array([0.01 * i, 0.0]) for i in range(1, 6)]
    tau, dm, mode = predict_arrival(hist_rec, tgt)
    assert tau is None and mode == "receding", (tau, dm, mode)
    print("ok test_predict_straight_and_circle_and_nearmiss")


def test_seg_point_dist():
    d, u = seg_point_dist(np.array([-0.03, 0.0]), np.array([0.03, 0.0]), np.array([0.0, 0.0]))
    assert d < 1e-9 and abs(u - 0.5) < 1e-9
    print("ok test_seg_point_dist")


def test_v_corner_no_warp():
    # Sharp V-shaped reversal 0.26m away from target: must NOT hallucinate tau=4s arrival!
    tgt = np.array([0.0, 0.0])
    hist = [np.array([0.27, 0.0]), np.array([0.29, 0.0]), np.array([0.30, 0.0]),
            np.array([0.28, 0.0]), np.array([0.26, 0.0])]
    tau, dm, mode = predict_arrival(hist, tgt, max_tau=8.0)
    # Physical TTA at 0.02 m/step is 13 steps; within max_tau=8.0 it cannot reach target (d_miss >= 0.08m)!
    assert dm >= 0.08, (tau, dm, mode)
    print("ok test_v_corner_no_warp")


if __name__ == "__main__":
    test_parse_instruction()
    test_predict_straight_and_circle_and_nearmiss()
    test_seg_point_dist()
    test_v_corner_no_warp()
