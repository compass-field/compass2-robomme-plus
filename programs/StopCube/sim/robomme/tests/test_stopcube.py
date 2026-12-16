"""Unit tests for StopCube fine skill (parsing, visit counting, curvature prediction, slow-cube timing, multi-cube)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry  # noqa: F401
from tasks.stopcube_plus import (
    CubeTracker,
    VisitController,
    extract_cube_components,
    parse_stop_instruction,
    seg_point_dist,
)


class TestStopCube(unittest.TestCase):
    def test_instruction_parsing(self):
        cases = [
            ("press the button to stop the cube just as it reaches the target for the fifth time", 5, True),
            ("press the button to stop the cube exactly at the target on its ninth visit", 9, True),
            ("press the button to stop the cube just as it reaches the target for the twelfth time", 12, True),
            ("press the button to stop the cube on its 15th visit", 15, True),
            ("press the button to stop the cube for the twenty-first time", 21, True),
            ("after the cube passes over the target six times, press the button on the next visit", 7, False),
            ("press the button to stop the blue cube on the green target for the third time", 3, False),
        ]
        for text, expected_n, expected_canon in cases:
            res = parse_stop_instruction(text)
            self.assertEqual(res["visit_count"], expected_n, msg=text)
            self.assertEqual(res["canonical"], expected_canon, msg=text)

    def test_seg_point_dist(self):
        a = np.array([-0.04, 0.0])
        b = np.array([0.04, 0.0])
        d, alpha = seg_point_dist(a, b, np.array([0.0, 0.0]))
        self.assertAlmostEqual(d, 0.0, places=6)
        self.assertAlmostEqual(alpha, 0.5, places=6)

    def test_visit_counter_rejects_ellipse_nearmiss(self):
        tgt = np.array([0.0, 0.0])
        vc = VisitController(target_n=5, tgt_xy=tgt, tgt_radius=0.036, press_lead_ticks=2.0)
        rx, ry = 0.0275, 0.15
        cx, cy = rx, 0.0
        for t in range(260):
            phi = t * (2.0 * math.pi / 50.0)
            xy = np.array([cx + rx * math.cos(phi), cy + ry * math.sin(phi)])
            vc.update(t, xy)
        self.assertEqual(len(vc.visits), 5)

    def test_curvature_predictor_on_fast_circle(self):
        tgt = np.array([0.0, 0.0])
        r = 0.060
        cx, cy = 0.0, r
        period = 18.0
        pts = [np.array([cx + r * math.cos(math.pi / 2 + t * 2 * math.pi / period),
                         cy + r * math.sin(math.pi / 2 + t * 2 * math.pi / period)]) for t in range(100)]
        tr = CubeTracker(pts[0], 0.031, 0.015, 0.0, np.array([-0.3, -0.3]), np.zeros((256, 256, 3), dtype=np.uint8))
        vc = VisitController(target_n=5, tgt_xy=tgt, tgt_radius=0.036, press_lead_ticks=2.0)
        vc.update(0, pts[0])
        fire_t = None
        for t in range(1, 100):
            v = pts[t] - pts[t - 1]
            s = float(np.linalg.norm(v))
            if tr.speed > 0.002:
                dth = math.atan2(v[1], v[0]) - math.atan2(tr.vel[1], tr.vel[0])
                dth = (dth + math.pi) % (2 * math.pi) - math.pi
                tr.omega = 0.6 * dth + 0.4 * tr.omega
            tr.xy, tr.vel, tr.speed = pts[t].copy(), v, s
            tr.hist.append((t, pts[t].copy(), True))
            vc.update(t, pts[t])
            if fire_t is None:
                ok, _ = vc.should_press(tr, lead_ticks=2.0)
                if ok:
                    fire_t = t
                    break
        self.assertIsNotNone(fire_t)
        err = float(np.linalg.norm(pts[fire_t + 2] - tgt))
        self.assertLess(err, 0.015, f"Fast circle error too large: {err*1000:.1f}mm")

    def test_slow_cube_waits_for_dead_center(self):
        # Slow cube (0.08 m/s = 0.4 cm/tick) entering d_enter=3.8cm MUST wait for center (~u_best=2.0), not fire early!
        tgt = np.array([0.0, 0.0])
        ys = np.arange(-0.12, 0.12, 0.004)
        pts = np.stack([np.zeros_like(ys), ys], axis=-1)
        tr = CubeTracker(pts[0], 0.031, 0.015, 0.0, np.array([-0.3, -0.3]), np.zeros((16, 16, 3), dtype=np.uint8))
        vc = VisitController(target_n=1, tgt_xy=tgt, tgt_radius=0.036, press_lead_ticks=2.0)
        vc.update(0, pts[0])
        fire_t = None
        for t in range(1, len(pts)):
            v = pts[t] - pts[t - 1]
            tr.xy, tr.vel, tr.speed = pts[t].copy(), v, float(np.linalg.norm(v))
            tr.hist.append((t, pts[t].copy(), True))
            vc.update(t, pts[t])
            ok, _ = vc.should_press(tr, lead_ticks=2.0)
            if ok:
                fire_t = t
                break
        self.assertIsNotNone(fire_t)
        err = float(np.linalg.norm(pts[fire_t + 2] - tgt))
        self.assertLess(err, 0.006, f"Slow cube pressed too early! err={err*1000:.1f}mm")

    def test_multi_cube_connected_components(self):
        # Two cubes separated by 6cm must stay 2 distinct components!
        rng = np.random.default_rng(0)
        c1 = np.column_stack([rng.uniform(-0.02, 0.02, 40), rng.uniform(-0.02, 0.02, 40), np.full(40, 0.031)])
        c2 = np.column_stack([rng.uniform(0.06, 0.10, 40), rng.uniform(-0.02, 0.02, 40), np.full(40, 0.031)])
        pts = np.vstack([c1, c2])
        comps = extract_cube_components(pts, np.zeros(80, int), np.zeros(80, int), None)
        self.assertEqual(len(comps), 2, f"Expected 2 cube components, got {len(comps)}")


if __name__ == "__main__":
    unittest.main()
