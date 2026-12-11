"""Unit tests for tasks.swing_xtimes_plus (NumPy-only, no simulator)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks import registry, plus_geo as pg
from tasks import swing_xtimes_plus as sx


def test_parse_instruction_variants():
    cases = [
        (
            "pick up the red cube, move it to the right-side target and then to the left-side target, "
            "repeating this right-to-left swing motion six times, then put down the cube and press the button to stop",
            ("red", "right", "left", 6),
        ),
        (
            "pick up the green cube, move it to the left-side target and then to the right-side target, "
            "repeating this left-to-right swing motion five times, then put down the cube and press the button to stop",
            ("green", "left", "right", 5),
        ),
        (
            "pick up the blue cube, move it to the top of the right-side target, then move it to the top of "
            "the left-side target, repeating this back-and-forth motion three times, finally press the button to stop",
            ("blue", "right", "left", 3),
        ),
        (
            "pick up the red cube, move it to the top of the right-side target, then put it down on the "
            "left-side target, finally press the button to stop",
            ("red", "right", "left", 1),
        ),
        (
            "pick up the yellow cube, move it to the left-side target and then to the right-side target, "
            "repeating this left-to-right swing motion 7 times, then put down the cube and press the button to stop",
            ("yellow", "left", "right", 7),
        ),
    ]
    for text, exp in cases:
        p = sx.parse_instruction(text)
        assert p.ok, f"parse failed for {text!r}: {p.reasons}"
        got = (p.target_color, p.first_side, p.second_side, p.num_repeats)
        assert got == exp, f"expected {exp}, got {got}"
    bad = sx.parse_instruction("do something strange with the table")
    assert not bad.ok
    print("ok test_parse_instruction_variants")


def _mk_obj(oid, xy, top, length, width, area, rgb, name, achrom=False, shape="irregular"):
    return pg.GeoObject(
        id=oid, xy=list(xy), top=top, area=area, length=length, width=width,
        yaw=0.0, shape=shape, kind="object",
        colour={"name": name, "rgb": list(rgb), "achromatic": achrom, "h": 0.0, "s": 0.0, "v": 0.5},
        bbox=[0, 0, 10, 10], edge=False, n_cells=50, pixel=(128, 128), n_pixels=100,
    )


def test_classify_scene_clean_and_uncertain():
    objs = [
        _mk_obj(1, (-0.11, -0.21), 0.008, 0.084, 0.082, 0.0052, (169, 169, 169), "grey", True, "round"),
        _mk_obj(2, (-0.10, 0.16), 0.008, 0.085, 0.082, 0.0053, (169, 169, 169), "grey", True, "round"),
        _mk_obj(3, (-0.24, 0.18), 0.033, 0.102, 0.096, 0.0085, (168, 168, 168), "grey", True, "irregular"),
        _mk_obj(4, (0.02, 0.08), 0.040, 0.060, 0.058, 0.0024, (230, 10, 10), "red", False, "irregular"),
        _mk_obj(5, (-0.18, -0.02), 0.040, 0.060, 0.058, 0.0024, (10, 230, 10), "green", False, "irregular"),
    ]
    sc = pg.Scene(cam="front", step=0, plane=(0.0, 0.0, 0.001), plane_inliers=1000, objects=objs, dropped=[], warnings=[])
    roles = sx.classify_scene(sc, sc, "red")
    assert not roles.uncertain_parts, f"unexpected uncertainty: {roles.uncertain_parts} {roles.reasons}"
    assert roles.target_cube.id == 4
    assert roles.button.id == 3
    assert roles.right_disk.id == 1
    assert roles.left_disk.id == 2
    assert [c.id for c in roles.other_cubes] == [5]

    # Ambiguous grey cubes under extreme colour loss -> must flag cube as uncertain
    objs_amb = list(objs[:3]) + [
        _mk_obj(4, (0.02, 0.08), 0.040, 0.060, 0.058, 0.0024, (120, 118, 118), "grey", True),
        _mk_obj(5, (-0.18, -0.02), 0.040, 0.060, 0.058, 0.0024, (122, 119, 118), "grey", True),
    ]
    sc_amb = pg.Scene(cam="front", step=0, plane=(0.0, 0.0, 0.001), plane_inliers=1000, objects=objs_amb, dropped=[], warnings=[])
    roles_amb = sx.classify_scene(sc_amb, sc_amb, "red")
    assert "cube" in roles_amb.uncertain_parts
    print("ok test_classify_scene_clean_and_uncertain")


def test_color_score_robustness():
    assert sx._color_score((144, 3, 3), "red") > 0.75
    assert sx._color_score((144, 3, 3), "green") < 0.10
    assert sx._color_score((13, 231, 13), "green") > 0.85
    assert sx._color_score((13, 13, 231), "blue") > 0.85
    print("ok test_color_score_robustness")


def test_registry_registered():
    from tasks import registry
    assert "SwingXtimes" in registry.TASKS
    print("ok test_registry_registered")


if __name__ == "__main__":
    test_parse_instruction_variants()
    test_classify_scene_clean_and_uncertain()
    test_color_score_robustness()
    test_registry_registered()
