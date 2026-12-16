#!/usr/bin/env python3
"""Unit tests for VideoRepick COMPASS2-High skill."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry  # noqa: F401
from tasks.videorepick_plus import (
    DetObj,
    Occluder,
    SceneGeom,
    VRVLMVerifier,
    VideoRepickField,
    merge_front_wrist_dets,
    parse_repeats,
)


def test_parse_repeats():
    cases = [
        ("watch the video carefully, identify the object that was picked up, then pick up and place down the same object twice, finally press the button to stop", (2, True)),
        ("watch the video carefully, then pick up the same block that was previously picked up again, finally put it down and press the button to stop", (1, True)),
        ("watch the video carefully, then repeatedly pick up and put down the same block that was previously picked up for three times, finally put it down and press the button to stop", (3, True)),
        ("pick up the same object 5 times and press the button", (5, True)),
        ("repick the object four times then stop", (4, True)),
        ("pick up the object thrice then press", (3, True)),
        ("do something unusual repeatedly", (1, False)),
    ]
    for instr, expected in cases:
        got = parse_repeats(instr)
        assert got == expected, f"parse_repeats({instr!r})={got}, expected {expected}"
    print("ok test_parse_repeats")


def test_merge_front_wrist_prefers_wrist():
    w = [DetObj(xy=np.array([0.03, -0.04]), top=0.04, area=0.0009, cam="wrist")]
    f = [
        DetObj(xy=np.array([0.035, -0.042]), top=0.04, area=0.0009, cam="front"),  # duplicate of wrist
        DetObj(xy=np.array([-0.20, 0.22]), top=0.04, area=0.0009, cam="front"),    # outside wrist FOV
    ]
    m = merge_front_wrist_dets(f, w, merge_r=0.024)
    assert len(m) == 2
    assert m[0].cam == "wrist" and m[1].cam == "front"
    print("ok test_merge_front_wrist_prefers_wrist")


def test_fresh_bumps_and_gripper_guard():
    class DummyCtx:
        step_limit = 600
        opts = {"reserve_steps": 140}
        log = staticmethod(lambda *a, **k: None)
        trace = staticmethod(lambda *a, **k: None)

    geom = SceneGeom(
        plane=(0.0, 0.0, 0.0),
        button_xy=np.array([-0.20, 0.0]),
        button_top=0.033,
        button_radius=0.042,
        occluders=[Occluder(xy=np.array([0.20, 0.0]), half_xy=np.array([0.03, 0.02]), top=0.30, area=0.0016)],
        expected_area=0.0009,
        expected_top=0.040,
        n_expected=6,
        front_occluded=True,
        lighting_unusual=False,
    )
    vlm = VRVLMVerifier(enabled=False, log=lambda *a, **k: None)
    f = VideoRepickField(
        DummyCtx(),
        geom,
        target_xy=np.array([0.03, -0.04]),
        distractor_xys=[np.array([0.03, 0.03]), np.array([-0.10, 0.08])],
        num_repeats=2,
        vlm=vlm,
        compile_meta={},
    )
    b1 = f._fresh_bumps(include_target=False, include_button=True)
    b2 = f._fresh_bumps(include_target=False, include_button=True)
    assert all(x is not y for x, y in zip(b1, b2)), "Bumps must never be shared across stages"
    assert any(b.name == "button_protect" for b in b1)
    assert any(b.name.startswith("occluder_") for b in b1)

    class DummyObs:
        def __init__(self, p, finger=0.04):
            self.p = np.asarray(p, float)
            self.finger = finger

    # Switch to pick phase and verify gripper guard blocks misaligned closure but permits aligned closure
    f._set_phase("pick")
    assert f.gripper(DummyObs([0.03, -0.04, 0.025]), -1.0) == -1.0, "aligned policy grasp must be allowed"
    assert f.gripper(DummyObs([0.03, 0.03, 0.025]), -1.0) == 1.0, "closure over distractor must be blocked"
    assert f.gripper(DummyObs([0.15, 0.15, 0.025]), -1.0) == 1.0, "far misaligned closure must be blocked"
    assert f.gripper(DummyObs([0.03, -0.04, 0.14]), -1.0) == 1.0, "high air closure must be blocked"
    print("ok test_fresh_bumps_and_gripper_guard")


if __name__ == "__main__":
    test_parse_repeats()
    test_merge_front_wrist_prefers_wrist()
    test_fresh_bumps_and_gripper_guard()
