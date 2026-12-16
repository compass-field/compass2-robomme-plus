"""Unit tests for ButtonUnmaskSwap perception, tracker, instruction parsing, and VLM helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks.bus_tracker import (
    ButtonUnmaskTracker,
    canon_color,
    classify_cube_color,
    in_front_occluder_shadow,
    parse_instruction_colors,
)
import tasks.registry  # noqa: F401
from tasks.button_unmask_swap_plus import _fresh_container_bumps


class TestButtonUnmaskSwap(unittest.TestCase):
    def test_parse_instruction_colors(self):
        self.assertEqual(
            parse_instruction_colors(
                "First press both buttons once, then pick up the container hiding the blue cube, "
                "followed by the one hiding the green cube, and finally the one hiding the red cube."
            ),
            ["blue", "green", "red"],
        )
        self.assertEqual(
            parse_instruction_colors(
                "first press both buttons on the table, then pick up the container hiding the red cube, "
                "finally pick up another container hiding the yellow cube"
            ),
            ["red", "yellow"],
        )
        self.assertEqual(
            parse_instruction_colors("first press both buttons, then pick up the orange block"),
            ["orange"],
        )
        self.assertEqual(canon_color("gray"), "grey")
        self.assertEqual(canon_color("violet"), "purple")

    def test_classify_cube_color_orange_vs_yellow(self):
        c_orange, _ = classify_cube_color([231, 160, 3])
        c_yellow, _ = classify_cube_color([231, 231, 3])
        c_red, _ = classify_cube_color([231, 3, 3])
        c_green, _ = classify_cube_color([3, 231, 3])
        c_blue, _ = classify_cube_color([3, 3, 231])
        c_purple, _ = classify_cube_color([176, 81, 214])
        c_black, _ = classify_cube_color([53, 53, 53])
        c_white, _ = classify_cube_color([222, 222, 222])
        self.assertEqual(c_orange, "orange")
        self.assertEqual(c_yellow, "yellow")
        self.assertEqual(c_red, "red")
        self.assertEqual(c_green, "green")
        self.assertEqual(c_blue, "blue")
        self.assertEqual(c_purple, "purple")
        self.assertEqual(c_black, "black")
        self.assertEqual(c_white, "white")

    def test_occluder_shadow(self):
        tb = {"x": 0.20, "y_min": -0.04, "y_max": 0.04, "y_med": 0.0, "z_max": 0.30}
        self.assertTrue(in_front_occluder_shadow(np.array([0.0, 0.0]), tb))
        self.assertFalse(in_front_occluder_shadow(np.array([0.0, 0.25]), tb))
        self.assertFalse(in_front_occluder_shadow(np.array([0.25, 0.0]), tb))

    def test_fresh_bumps_vanish_below_transit_z(self):
        tr = ButtonUnmaskTracker("pick up the container hiding the red cube")
        tr.table_z = 0.0
        tr.covered = True
        tr._bind_initial_containers(10, [{"xy": np.array([0.0, 0.0]), "area_cm2": 36.0, "split": False}])
        b1 = _fresh_container_bumps(tr)
        b2 = _fresh_container_bumps(tr)
        self.assertIsNot(b1[0], b2[0])
        b1[0].fit(np.array([0.1, 0.1, 0.14]))
        # At transit_z = 0.22 m, bump must be 0!
        self.assertEqual(float(b1[0].value(np.array([0.0, 0.0, 0.22]))), 0.0)


if __name__ == "__main__":
    unittest.main()
