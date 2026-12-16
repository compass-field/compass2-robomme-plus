#!/usr/bin/env python3
"""NumPy-only unit tests for tasks/swingxtimes_plus.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry  # noqa: E402,F401
from tasks import swingxtimes_plus as sx  # noqa: E402


def test_parse_instruction_variants():
    cases = [
        ("pick up the red cube, move it to the right-side target and then to the left-side target, repeating this right-to-left swing motion six times, then put down the cube and press the button to stop",
         "red", "right", 6, True),
        ("pick up the green cube, move it to the left-side target and then to the right-side target, repeating this left-to-right swing motion five times, then put down the cube and press the button to stop",
         "green", "left", 5, True),
        ("pick up the blue cube, move it to the top of the right-side target, then put it down on the left-side target, finally press the button to stop",
         "blue", "right", 1, True),
        ("pick up the yellow cube, move it to the left target and then to the right target, repeating 9 times, then press the button",
         "yellow", "left", 9, True),
        ("pick up the gray cube, move to the right-side target then left-side target twice, then press the button",
         "grey", "right", 2, True),
        ("do something unusual with the mystery block",
         None, "right", 1, False),
    ]
    for txt, col, side, rep, conf in cases:
        p = sx.parse_instruction(txt)
        assert p.target_color == col, f"color mismatch for {txt}: {p}"
        assert p.first_side == side, f"side mismatch for {txt}: {p}"
        assert p.num_repeats == rep, f"rep mismatch for {txt}: {p}"
        assert p.confident == conf, f"conf mismatch for {txt}: {p}"
    print("ok test_parse_instruction_variants")


def test_color_scoring():
    assert sx.color_match_score([230, 10, 10], "red", "red") > 0.85
    assert sx.color_match_score([10, 230, 10], "red", "green") < 0.2
    assert sx.color_match_score([10, 230, 10], "green", "green") > 0.85
    assert sx.color_match_score([10, 10, 230], "blue", "blue") > 0.85
    assert sx.color_match_score([230, 220, 20], "yellow", "yellow") > 0.80
    assert sx.color_match_score([160, 160, 160], "grey", "grey") > 0.70
    print("ok test_color_scoring")


def test_registry_has_swingxtimes():
    assert "SwingXtimes" in registry.TASKS
    spec = registry.get("SwingXtimes")
    assert spec.skill == "swingxtimes"
    assert spec.injector == "tools.swingxtimes.inject:make"
    print("ok test_registry_has_swingxtimes")


if __name__ == "__main__":
    test_parse_instruction_variants()
    test_color_scoring()
    test_registry_has_swingxtimes()
