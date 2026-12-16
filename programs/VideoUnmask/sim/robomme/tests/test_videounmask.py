"""Unit tests for VideoUnmask instruction parsing, color classification, and registry."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry
from tasks import videounmask_plus as vu


class TestVideoUnmaskUnit(unittest.TestCase):
    def test_registered(self):
        self.assertIn("VideoUnmask", registry.TASKS)
        self.assertEqual(registry.TASKS["VideoUnmask"].skill, "videounmask")

    def test_parse_original_single(self):
        g, f = vu.parse_instruction("watch the video carefully, then pick up the container hiding the red cube")
        self.assertEqual(f, [])
        self.assertEqual([(x["color"], x["all"], x["count"]) for x in g], [("red", False, 1)])

    def test_parse_original_double(self):
        g, f = vu.parse_instruction(
            "watch the video carefully, then pick up the container hiding the blue cube, finally pick up another container hiding the green cube"
        )
        self.assertEqual(f, [])
        self.assertEqual([(x["color"], x["all"], x["count"]) for x in g], [("blue", False, 1), ("green", False, 1)])

    def test_parse_plus_easy(self):
        g, f = vu.parse_instruction(
            "Watch the video carefully, then pick up the container hiding the blue cube, followed by the one hiding the red cube, and finally the one hiding the green cube."
        )
        self.assertEqual(f, [])
        self.assertEqual([(x["color"], x["all"], x["count"]) for x in g], [("blue", False, 1), ("red", False, 1), ("green", False, 1)])

    def test_parse_plus_medium_hard(self):
        g, f = vu.parse_instruction(
            "Watch the video carefully, then pick up the container hiding the green cube, followed by all containers hiding blue cubes, and finally all containers hiding red cubes."
        )
        self.assertEqual(f, [])
        self.assertEqual([(x["color"], x["all"], x["count"]) for x in g], [("green", False, 1), ("blue", True, None), ("red", True, None)])

        g2, f2 = vu.parse_instruction(
            "Watch the video carefully, then pick up all containers hiding green cubes, followed by all containers hiding blue cubes, and finally the one hiding the red cube."
        )
        self.assertEqual(f2, [])
        self.assertEqual([(x["color"], x["all"], x["count"]) for x in g2], [("green", True, None), ("blue", True, None), ("red", False, 1)])

    def test_parse_non_rgb_and_special(self):
        g, f = vu.parse_instruction("Watch carefully, then pick up both containers hiding purple cubes, then the orange cube")
        self.assertEqual(f, [])
        self.assertEqual([(x["color"], x["all"], x["count"]) for x in g], [("purple", False, 2), ("orange", False, 1)])

        g2, f2 = vu.parse_instruction("Pick up all containers except the yellow cube")
        self.assertTrue(any("except" in x for x in f2))

    def test_classify_colors(self):
        cases = [
            ([230, 5, 5], "red"),
            ([5, 230, 5], "green"),
            ([5, 5, 230], "blue"),
            ([231, 231, 4], "yellow"),
            ([231, 160, 4], "orange"),
            ([176, 81, 214], "purple"),
            ([225, 225, 225], "white"),
            ([50, 50, 50], "black"),
            ([135, 135, 135], "grey"),
            ([10, 220, 220], "cyan"),
        ]
        for rgb, expected in cases:
            got, _, _ = vu.classify_rgb_color(np.array(rgb, dtype=float))
            self.assertEqual(got, expected, f"rgb={rgb} expected {expected} got {got}")



    def test_retry_wraparound_no_crash(self):
        import types
        import numpy as np
        ctx = types.SimpleNamespace(
            log=lambda *_a, **_k: None,
            opts={},
            runtime=types.SimpleNamespace(restore_orientation=True),
            instruction="pick blue then red", step_limit=800, trace=None, episode=types.SimpleNamespace(obs=types.SimpleNamespace(p=np.array([0.0, 0.0, 0.52]))),
        )
        c1 = vu.ContainerInfo(id=1, xy=np.array([0.0, 0.0]), top=0.072, area=0.0056, length=0.075, width=0.075, cube_color="blue")
        c2 = vu.ContainerInfo(id=2, xy=np.array([0.12, 0.0]), top=0.072, area=0.0056, length=0.075, width=0.075, cube_color="red")
        f = vu.VideoUnmaskField(
            ctx=ctx,
            containers=[c1, c2],
            tall_occluders=[],
            target_groups=[{"color": "blue", "ids": [1]}, {"color": "red", "ids": [2]}],
            table_z=0.0,
            binding_meta={"route": "geo_only"},
        )
        o = types.SimpleNamespace(p=np.array([0.0, 0.0, 0.25]), finger=0.04, cmd_gripper=1.0)
        for i in range(10):
            evs = []
            f._choose_next_retry_approach(1, o, f"empty_{i}", evs)
            self.assertEqual(f.current_target_id, 1, "must never skip unpicked color group")
            self.assertTrue(len(evs) >= 1)

if __name__ == "__main__":
    unittest.main()
