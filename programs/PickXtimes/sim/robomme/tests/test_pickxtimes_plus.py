"""Unit tests for PickXtimes COMPASS2-High task field primitives."""
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import pickxtimes_plus as px


def test_parse_instruction():
    c, n, u = px.parse_instruction("pick up the green cube and place it on the target, repeating this pick-and-place action eight times, then press the button to stop.")
    assert (c, n, u) == ("green", 8, False), (c, n, u)

    c, n, u = px.parse_instruction("pick up the red cube and place it on the target, then press the button to stop")
    assert (c, n, u) == ("red", 1, False), (c, n, u)

    c, n, u = px.parse_instruction("pick up the yellow cube and place it on the target, repeating this action 12 times, then press the button to stop")
    assert (c, n, u) == ("yellow", 12, False), (c, n, u)

    c, n, u = px.parse_instruction("pick up the blue cube and place it on the target, repeating this action twice, then press the button to stop")
    assert (c, n, u) == ("blue", 2, False), (c, n, u)

    c, n, u = px.parse_instruction("pick up the mystery object and repeat several times")
    assert u is True


def test_color_match_score():
    assert px.color_match_score([5, 231, 5], "green") > 0.85
    assert px.color_match_score([231, 5, 5], "green") < 0.10
    assert px.color_match_score([231, 231, 10], "yellow") > 0.85
    assert px.color_match_score([231, 231, 10], "green") < 0.30
    assert px.color_match_score([10, 10, 230], "blue") > 0.85
    assert px.color_match_score([20, 20, 20], "black") > 0.70
    assert px.color_match_score([240, 240, 240], "white") > 0.70


def test_rim_circle_fit_partial_occlusion():
    # True circle centered at (0.05, -0.02) with radius 0.042, only 45% visible (half occluded by cube!)
    true_c = np.array([0.05, -0.02])
    R = 0.042
    rng = np.random.default_rng(0)
    ang = rng.uniform(-0.8, 1.5, size=180)
    rad = R * np.sqrt(rng.uniform(0.35, 1.0, size=180))
    pts = true_c[None, :] + np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    # Naive median has huge bias (~2.5 cm), rim circle fit should recover < 5 mm!
    med_err = float(np.linalg.norm(np.median(pts, axis=0) - true_c))
    fit_c, _span = px._fit_rim_circle(pts, R, true_c + np.array([0.01, -0.01]))
    fit_err = float(np.linalg.norm(fit_c - true_c))
    assert med_err > 0.015, f"expected median bias, got {med_err}"
    assert fit_err < 0.008, f"rim fit error too high: {fit_err}"


def test_circular_arc_prediction():
    # Synthetic circular orbit R=0.12, omega=0.8 rad/s
    binding = px.SceneBinding(
        target_color="green", repeats=3,
        cube_xy=np.array([0.0, 0.0]), cube_top=0.04, cube_area=0.0019, cube_rgb=np.array([0., 220., 0.]),
        pad_xy=np.array([0.12, 0.0]), pad_top=0.008, pad_radius=0.042,
        pad_model={"chromatic": True, "rgb": np.array([187., 90., 224.]), "std": np.array([30., 30., 30.]), "px_count": 100},
        button_xy=np.array([-0.25, -0.25]), button_top=0.033, button_half=0.048,
        distractors=[], table_plane=(0.0, 0.0, 0.0),
    )
    tr = px.TargetPadTracker(binding)
    om = 0.8
    R = 0.12
    center = np.array([-0.05, 0.05])
    tr.history = []
    for k in range(30):
        t = k / 20.0
        p = center + R * np.array([math.cos(om * t), math.sin(om * t)])
        tr.xy = p.copy()
        tr.history.append((k, p.copy(), True))
    tr._update_kinematics()
    # Predict 0.4s ahead
    t_fut = 29 / 20.0 + 0.4
    true_fut = center + R * np.array([math.cos(om * t_fut), math.sin(om * t_fut)])
    pred_fut = tr.predict(0.4)
    err = float(np.linalg.norm(pred_fut - true_fut))
    assert err < 0.015, f"circular arc pred err too high: {err:.4f}m"
    assert tr.is_moving and tr.ever_moved


if __name__ == "__main__":
    test_parse_instruction()
    test_color_match_score()
    test_rim_circle_fit_partial_occlusion()
    test_circular_arc_prediction()
    print("ALL UNIT TESTS PASSED!")


def test_vertical_lift_and_btn_press_no_bump_deadlock():
    """Regression test for v7: vertical lift from low z and vertical btn_press near a cube must never deadlock or detour-oscillate."""
    import numpy as np
    from field import correction_path
    from tasks.pickxtimes_plus import PickXtimesField

    f = PickXtimesField.__new__(PickXtimesField)
    f.cycles_done = 3
    f.cube_xy = np.array([-0.139, -0.0246])
    f.button_xy = np.array([-0.235, -0.082])
    f.button_top = 0.033
    f.distractors = [
        {"xy": np.array([-0.145, -0.075]), "L": 0.055, "W": 0.055, "color": "blue"},
    ]
    f._pick_prompt = "pick up the red cube"
    f._btn_prompt = "press the button to stop"
    f.pad_tracker = type("P", (), {"xy": np.array([0.0, 0.0])})()

    # 1. Lift from z=0.0136 (below bump centre z=0.022) must rise strictly upward
    f.phase = "lift"
    start_lift = np.array([-0.139, -0.0246, 0.0136])
    st_lift = f._build_stage(goal_override=np.array([-0.139, -0.0246, 0.168]))
    pts_lift, _ = correction_path(st_lift, start_lift, 4, max_step=0.014)
    assert pts_lift[-1, 2] > start_lift[2] + 0.04, f"lift deadlocked: {pts_lift}"

    # 2. btn_press from z=0.152 with distractor 9cm away must descend monotonically (no z=0.165 detour bounce)
    f.phase = "btn_press"
    start_btn = np.array([-0.235, -0.082, 0.152])
    st_btn = f._build_stage(goal_override=np.array([-0.235, -0.082, 0.026]))
    pts_btn, _ = correction_path(st_btn, start_btn, 3, max_step=0.010)
    assert pts_btn[0, 2] < start_btn[2] - 0.005, f"btn_press bounced upward: {pts_btn}"
    assert pts_btn[-1, 2] < start_btn[2] - 0.025, f"btn_press stalled: {pts_btn}"
