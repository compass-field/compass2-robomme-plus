"""Unit tests for VideoUnmaskSwap Compass2 task modules (no simulator required)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import vus_tracker as vt
from tasks import registry; from tasks import vus_plus as vp


def test_parse_instruction():
    reqs, unc = vt.parse_instruction(
        "Watch the video carefully, then pick up the container hiding the red cube, "
        "followed by all containers hiding green cubes, and finally the one hiding the blue cube."
    )
    assert not unc
    assert [(r["colour"], r["mode"]) for r in reqs] == [("red", "one"), ("green", "all"), ("blue", "one")]

    reqs2, unc2 = vt.parse_instruction(
        "watch the video carefully, then pick up the container hiding the green cube, "
        "finally pick up another container hiding the blue cube"
    )
    assert not unc2
    assert [(r["colour"], r["mode"]) for r in reqs2] == [("green", "one"), ("blue", "one")]

    reqs3, unc3 = vt.parse_instruction("pick up everything except the red cube")
    assert unc3
    print("ok test_parse_instruction")


def test_colour_discrimination():
    orange_cube = {"hue_colour": vt.hue_colour_name([231, 160, 4]), "wb_hue_colour": "orange", "colour": "yellow", "wb_colour": "yellow"}
    yellow_cube = {"hue_colour": vt.hue_colour_name([231, 231, 5]), "wb_hue_colour": "yellow", "colour": "yellow", "wb_colour": "yellow"}
    red_cube = {"hue_colour": vt.hue_colour_name([231, 4, 4]), "wb_hue_colour": "red", "colour": "red", "wb_colour": "red"}
    assert orange_cube["hue_colour"] == "orange"
    assert yellow_cube["hue_colour"] == "yellow"
    assert red_cube["hue_colour"] == "red"
    assert not vt.colour_matches("red", orange_cube)[0]
    assert not vt.colour_matches("yellow", orange_cube)[0]
    assert vt.colour_matches("orange", orange_cube)[0]
    assert vt.colour_matches("red", red_cube)[0]
    print("ok test_colour_discrimination")


def test_tracker_swap_and_occlude():
    tr = vt.ContainerTracker()
    c0 = [{"xy": np.array([0.0, -0.10]), "area": 0.003, "top": 0.072},
          {"xy": np.array([0.0, 0.10]), "area": 0.003, "top": 0.072}]
    tr.init_from_containers(c0, {1: {"hue_colour": "red"}, 2: {"hue_colour": "blue"}}, step=0)
    # Smooth two-lane swap over 20 steps
    for k in range(1, 21):
        u = k / 20.0
        th = np.pi * u
        p1 = np.array([0.07 * np.sin(th), -0.10 * np.cos(th)])
        p2 = np.array([-0.07 * np.sin(th), 0.10 * np.cos(th)])
        dets = [{"xy": p1, "area": 0.003, "top": 0.072}, {"xy": p2, "area": 0.003, "top": 0.072}]
        tr.step(dets, src_idx=k)
    assert np.linalg.norm(tr.tracks[1]["xy"] - np.array([0.0, 0.10])) < 0.01
    assert np.linalg.norm(tr.tracks[2]["xy"] - np.array([0.0, -0.10])) < 0.01
    assert tr.health()["merges"] == 0
    # Arm occlusion preserves position without losing track
    tr.step([{"xy": np.array([0.0, -0.10]), "area": 0.003, "top": 0.072}], src_idx=21,
            mask_near_xy=np.array([0.0, 0.10]), expect_static=True)
    assert tr.tracks[1]["miss"] == 0
    print("ok test_tracker_swap_and_occlude")


def test_fresh_bumps_per_stage():
    other = [np.array([0.1, 0.1]), np.array([-0.1, -0.1])]
    tall = [{"xy": np.array([0.2, 0.0]), "top": 0.30, "length": 0.05, "width": 0.05}]
    b1 = vp._fresh_bumps(other, tall)
    b2 = vp._fresh_bumps(other, tall)
    assert all(x is not y for x, y in zip(b1, b2))
    # Verify non-target bin bumps vanish above transit height z=0.145m
    st = vp.Stage(name="t", goal=np.array([0.0, 0.0, 0.145]), sigma=np.array([0.025, 0.025, 0.035]),
                  workspace=vp.Workspace(np.array([0.0, 0.0, 0.145]), radius=0.06, z_max=0.26),
                  bumps=vp._fresh_bumps(other, []))
    assert st.phi(np.array([0.1, 0.1, 0.16])) < 1e-6
    print("ok test_fresh_bumps_per_stage")




def test_static_no_merge_and_gripper_guard():
    import types
    tr = vt.ContainerTracker()
    c = [{"xy": np.array([0.0, 0.0]), "area": 0.003, "top": 0.072},
         {"xy": np.array([0.04, 0.0]), "area": 0.003, "top": 0.072}]
    tr.init_from_containers(c, {1: {"hue_colour": "red", "colour": "red", "wb_hue_colour": "red", "wb_colour": "red", "rgb": [220, 30, 30]}}, step=0)
    # Static occlusion drop must NOT flag merge or jump > 0.048m
    tr.step([{"xy": np.array([0.04, 0.0]), "area": 0.003, "top": 0.072}], src_idx=1, expect_static=True)
    assert len(tr.merges) == 0
    assert np.linalg.norm(tr.tracks[1]["xy"] - np.array([0.0, 0.0])) < 0.01

    # Mock VUSField gripper guard and actively-holding premise skip
    f = types.SimpleNamespace(
        substage="retreat",
        final_picked_hold=False,
        settled=True,
        holding_container=False,
        in_putdown_or_retreat=False,
    )
    assert vp.VUSField.gripper(f, types.SimpleNamespace(p=np.array([0.0, 0.0, 0.06])), -1.0) == 1.0
    f.substage = "putdown"
    assert vp.VUSField.gripper(f, types.SimpleNamespace(p=np.array([0.0, 0.0, 0.15])), 1.0) == -1.0
    assert vp.VUSField.gripper(f, types.SimpleNamespace(p=np.array([0.0, 0.0, 0.07])), 1.0) == 1.0
    f.substage = "done"
    f.final_picked_hold = True
    assert vp.VUSField.gripper(f, types.SimpleNamespace(p=np.array([0.0, 0.0, 0.22])), 1.0) == -1.0

    prem = vp.TargetStillTherePremise(f)
    f.substage = "pick"
    res = prem.check(types.SimpleNamespace(finger=0.022, cmd_gripper=-1.0, p=np.array([0.0, 0.0, 0.17])), 10)
    assert res.verdict == vp.OK
    print("ok test_static_no_merge_and_gripper_guard")




def test_policy_only_grasp_and_forced_plan():
    import types
    tr = vt.ContainerTracker()
    c = [{"xy": np.array([0.0, 0.0]), "area": 0.003, "top": 0.072},
         {"xy": np.array([0.12, 0.0]), "area": 0.003, "top": 0.072}]
    tr.init_from_containers(c, {1: {"hue_colour": "red", "colour": "red", "wb_hue_colour": "red", "wb_colour": "red", "rgb": [220, 30, 30]}}, step=0)
    f = types.SimpleNamespace(
        monitor=types.SimpleNamespace(hold=False),
        settled=True,
        substage="pregrasp",
        q_idx=0,
        queue=[{"tid": 1, "colour": "red", "xy": np.array([0.0, 0.0])}],
        tracker=tr,
        tall_obstacles=[],
        cur_approach="top-grasp",
        put_xy=None,
        putdown_cycles=0,
        final_picked_hold=False,
        detour_xy=None,
        ctx=types.SimpleNamespace(instruction="test"),
    )
    f.current_item = lambda: vp.VUSField.current_item(f)
    f.current_target_xy = lambda: vp.VUSField.current_target_xy(f)
    f._other_container_xys = lambda exclude_tid=None: vp.VUSField._other_container_xys(f, exclude_tid=exclude_tid)
    f._approach_offset = lambda: vp.VUSField._approach_offset(f)
    f._build_stage = lambda cur_p: vp.VUSField._build_stage(f, cur_p)
    f.stage = lambda: f._build_stage(np.array([0.0, 0.0, 0.145]))

    o = types.SimpleNamespace(p=np.array([0.0, 0.0, 0.145]))
    fp = vp.VUSField.forced_plan(f, o)
    assert fp is not None and all(g == 1.0 for g in fp["grippers"]), "pregrasp must stay open (+1.0)"
    assert "contact" not in fp["name"] and "closes the gripper" not in fp["name"]

    f.substage = "pick_grasp"
    assert vp.VUSField.forced_plan(f, o) is None, "pick_grasp must stay with policy"
    st = f.stage()
    assert st.gripper == 1.0 and st.workspace.z_max <= 0.12
    assert "watch the video carefully, then pick up the container hiding the red cube" == st.prompt
    print("ok test_policy_only_grasp_and_forced_plan")


if __name__ == "__main__":
    test_parse_instruction()
    test_colour_discrimination()
    test_tracker_swap_and_occlude()
    test_fresh_bumps_per_stage()
    test_static_no_merge_and_gripper_guard()
    test_policy_only_grasp_and_forced_plan()
