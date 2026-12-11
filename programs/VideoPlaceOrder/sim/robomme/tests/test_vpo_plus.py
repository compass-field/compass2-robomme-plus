#!/usr/bin/env python3
"""Unit tests for VideoPlaceOrder Compass2 fine skill (tasks/vpo_plus.py)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks import plus_geo as pg
from tasks import registry  # noqa: F401
from tasks import vpo_plus as vpo


def _fake_obj(oid, xy, top, area, colour_name="red", rgb=(220, 20, 20), s=0.9, v=0.85):
    return pg.GeoObject(
        id=oid, xy=np.asarray(xy, dtype=float), top=top, area=area,
        length=0.05, width=0.05, yaw=0.0, shape="round", kind="object",
        colour={"name": colour_name, "rgb": list(rgb), "s": s, "v": v},
        bbox=(0, 0, 10, 10), edge=False, n_cells=100, pixel=(100, 100), n_pixels=100,
    )


def test_parse_instruction():
    p = vpo.parse_instruction("watch the video carefully, then place the blue cube on the third target it was previously placed on")
    assert p["ordinal"] == 3 and p["color"] == "blue", p
    p2 = vpo.parse_instruction("place the red block on the 4th target")
    assert p2["ordinal"] == 4 and p2["color"] == "red", p2
    p3 = vpo.parse_instruction("put the green cube on the last target it visited")
    assert p3["ordinal"] == -1 and p3["color"] == "green", p3
    p4 = vpo.parse_instruction("place the gray cube on the second-to-last target")
    assert p4["ordinal"] == -2 and p4["color"] == "grey", p4
    print("ok test_parse_instruction")


def test_classify_objects_geometry_first():
    objs = [
        _fake_obj(1, [0.0, 0.0], top=0.008, area=0.0050, colour_name="grey", rgb=(150, 150, 150), s=0.0),
        _fake_obj(2, [0.1, 0.0], top=0.005, area=0.0046, colour_name="white", rgb=(230, 230, 230), s=0.0),
        _fake_obj(3, [-0.1, 0.1], top=0.040, area=0.0019, colour_name="red", rgb=(200, 10, 10)),
        _fake_obj(4, [0.12, 0.12], top=0.033, area=0.0058, colour_name="yellow", rgb=(170, 165, 110)),
    ]
    cls = vpo.classify_objects(objs)
    assert len(cls["targets"]) == 2
    assert len(cls["cubes"]) == 1
    assert len(cls["buttons"]) == 1
    print("ok test_classify_objects_geometry_first")


def test_color_selection_under_tint():
    # Under warm tint, blue cube is dark blue (5, 10, 110), green is (30, 220, 20), red is (210, 25, 10)
    cubes = [
        _fake_obj(1, [0.0, 0.0], 0.04, 0.0019, "red", (210, 25, 10), s=0.9, v=0.82),
        _fake_obj(2, [0.1, 0.0], 0.04, 0.0019, "green", (30, 220, 20), s=0.85, v=0.86),
        _fake_obj(3, [0.2, 0.0], 0.04, 0.0019, "blue", (5, 10, 110), s=0.95, v=0.43),
    ]
    idx, scores, checks = vpo.select_target_cube(cubes, cubes, "blue")
    assert idx == 2 and all(ok for ok, _ in checks), (idx, scores, checks)

    # Ambiguous grey-on-grey cubes must fail evidence check!
    grey_cubes = [
        _fake_obj(1, [0.0, 0.0], 0.04, 0.0019, "grey", (140, 140, 140), s=0.02, v=0.55),
        _fake_obj(2, [0.1, 0.0], 0.04, 0.0019, "grey", (145, 145, 145), s=0.02, v=0.57),
    ]
    idx2, scores2, checks2 = vpo.select_target_cube(grey_cubes, grey_cubes, "red")
    assert not all(ok for ok, _ in checks2), (idx2, scores2, checks2)
    print("ok test_color_selection_under_tint")


def test_slot_tracker_swap_occlusion_and_flyover():
    # 4 slots in a line: S0(-0.3,0), S1(-0.1,0), S2(0.1,0), S3(0.3,0)
    # T0(S0) swaps with T2(S2), flying RIGHT OVER empty slot S1 mid-flight while T1(S1) swaps with T3(S3)!
    # Also test that an occluded stationary slot is NOT stolen!
    slots = [np.array([-0.3, 0.0]), np.array([-0.1, 0.0]), np.array([0.1, 0.0]), np.array([0.3, 0.0])]
    tr = vpo.SlotTargetTracker(slots)
    # Initial frame
    tr.step(0, [s.copy() for s in slots], ["present"] * 4)
    # Swap T0 <-> T2 along curved lanes, while S1 is OCCLUDED and S3 is PRESENT
    n_steps = 12
    for step_i in range(1, n_steps + 1):
        u = step_i / n_steps
        p0 = np.array([-0.3 + 0.4 * u, 0.06 * np.sin(np.pi * u)])
        p2 = np.array([0.1 - 0.4 * u, -0.06 * np.sin(np.pi * u)])
        # S1 is occluded (not in dets, status='occluded')!
        dets = [p0, p2, slots[3].copy()]
        sstat = ["empty" if 0 < step_i < n_steps else "present", "occluded",
                 "empty" if 0 < step_i < n_steps else "present", "present"]
        tr.step(step_i * 3, dets, sstat)
    # Settle frame
    tr.step(40, [s.copy() for s in slots], ["present"] * 4)
    assert tr.bijection_ok(), tr.health()
    assert tr.tracks[0].slot == 2, f"expected T0->S2, got S{tr.tracks[0].slot}"
    assert tr.tracks[2].slot == 0, f"expected T2->S0, got S{tr.tracks[2].slot}"
    assert tr.tracks[1].slot == 1, f"occluded T1 was stolen! got S{tr.tracks[1].slot}"
    assert tr.tracks[3].slot == 3, f"stationary T3 moved! got S{tr.tracks[3].slot}"
    print("ok test_slot_tracker_swap_occlusion_and_flyover")




def test_slot_tracker_dt1_flyover_no_midflight_anchor():
    """At full 20 Hz (dt=1), a target flying through an empty slot spends 3-4 frames inside r=0.025m and must NOT anchor."""
    slots = [np.array([-0.2, 0.0]), np.array([0.0, 0.0]), np.array([0.2, 0.0]), np.array([0.0, 0.25])]
    tr = vpo.SlotTargetTracker(slots)
    tr.step(0, [s.copy() for s in slots], ["present"] * 4)
    # Simultaneously swap T0(S0) <-> T2(S2) STRAIGHT THROUGH empty S1, while T1(S1) <-> T3(S3) vertically!
    n = 26
    for k in range(1, n + 1):
        u = k / n
        # T0 passes right through S1=(0,0) around k=13 at ~0.015 m/step (spending ~3 frames within 0.025m of S1!)
        p0 = np.array([-0.2 + 0.4 * u, 0.0])
        p2 = np.array([0.2 - 0.4 * u, -0.09 * np.sin(np.pi * u)])
        p1 = np.array([0.08 * np.sin(np.pi * u), 0.25 * u])
        p3 = np.array([-0.08 * np.sin(np.pi * u), 0.25 * (1 - u)])
        sstat = ["empty" if k < n else "present"] * 4
        tr.step(k, [p0, p1, p2, p3], sstat)
    tr.step(n + 1, [s.copy() for s in slots], ["present"] * 4)
    tr.step(n + 2, [s.copy() for s in slots], ["present"] * 4)
    assert tr.bijection_ok(), tr.health()
    assert tr.tracks[0].slot == 2, f"T0 anchored mid-flight at S1! got S{tr.tracks[0].slot}"
    assert tr.tracks[2].slot == 0, f"expected T2->S0, got S{tr.tracks[2].slot}"
    assert tr.tracks[1].slot == 3, f"expected T1->S3, got S{tr.tracks[1].slot}"
    assert tr.tracks[3].slot == 1, f"expected T3->S1, got S{tr.tracks[3].slot}"
    print("ok test_slot_tracker_dt1_flyover_no_midflight_anchor")


if __name__ == "__main__":
    test_parse_instruction()
    test_classify_objects_geometry_first()
    test_color_selection_under_tint()
    test_slot_tracker_swap_occlusion_and_flyover()
    test_slot_tracker_dt1_flyover_no_midflight_anchor()
