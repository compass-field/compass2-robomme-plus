#!/usr/bin/env python3
"""Offline unit & edge-case tests for VideoPlaceOrder perception, parser, swap solver, and premises."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import registry  # noqa: E402
from tasks import premises as pr  # noqa: E402
from tasks import vpo_plus as vp  # noqa: E402


def test_instruction_parser():
    cases = [
        ("watch the video carefully, then place the red cube on the fourth target it was previously placed on", ("red", 4)),
        ("watch the video carefully and place the green cube on the 3rd target where it was placed", ("green", 3)),
        ("place the blue block on the last target it visited", ("blue", -1)),
        ("put the yellow cube on the second-to-last target it was placed on", ("yellow", -2)),
        ("place the crimson cube on the penultimate target", ("red", -2)),
        ("place the emerald cube on the final target", ("green", -1)),
        ("place the navy box on the 7th target", ("blue", 7)),
        ("place the purple cube on the third to last target", ("purple", -3)),
    ]
    for instr, expected in cases:
        got = vp.parse_instruction(instr)
        assert got == expected, f"parse_instruction({instr!r}) = {got}, expected {expected}"
    print("ok test_instruction_parser")


def test_synthetic_swap_permutations():
    """Verify two-lane 2-pair simultaneous swap, 3-cycle, straight-line swap, and static-blob filtering."""
    slots = [
        np.array([-0.20, -0.20]),
        np.array([-0.20, +0.20]),
        np.array([+0.05, -0.20]),
        np.array([+0.05, +0.20]),
    ]
    static_btn = np.array([+0.15, 0.00])
    ts = list(range(0, 28, 3))

    # 1. Simultaneous 2-pair: (0 <-> 3) and (1 <-> 2), lane_offset=0.09, WITH stationary button blob (265 px)
    win_blobs = []
    for t in ts:
        s = np.clip(t / 26.0, 0.0, 1.0)
        p0, _ = vp._arc_points(slots[0], slots[3], s, 0.09)
        p3, _ = vp._arc_points(slots[3], slots[0], s, 0.09)
        _, p1 = vp._arc_points(slots[1], slots[2], s, 0.09)
        _, p2 = vp._arc_points(slots[2], slots[1], s, 0.09)
        win_blobs.append([(p0, 95), (p3, 95), (p1, 95), (p2, 95), (static_btn, 265)])

    scored = []
    for m in vp._all_perfect_matchings([0, 1, 2, 3]):
        edges = vp._matching_to_edges(m)
        tot, _, o2p = vp.score_permutation_opt(edges, win_blobs, slots, ts, 4, 22,
                                               allow_straight=False, static_xy=[static_btn])
        scored.append((tot, o2p, sorted(tuple(sorted(p)) for p in m)))
    scored.sort()
    assert scored[0][2] == [(0, 3), (1, 2)], f"2-pair mismatch: {scored}"
    assert scored[0][1] < 0.02, f"static button not filtered from obs_to_pred: {scored[0]}"
    assert scored[1][0] - scored[0][0] > 0.06, f"2-pair margin too small: {scored}"

    # 2. 3-cycle: 0 -> 1 -> 2 -> 0
    win_blobs_3 = []
    for t in ts:
        s = np.clip(t / 26.0, 0.0, 1.0)
        p0, _ = vp._arc_points(slots[0], slots[1], s, 0.05)
        p1, _ = vp._arc_points(slots[1], slots[2], s, 0.05)
        p2, _ = vp._arc_points(slots[2], slots[0], s, 0.05)
        win_blobs_3.append([(p0, 90), (p1, 90), (p2, 90), (slots[3], 90)])

    c012, _, _ = vp.score_permutation_opt([(0, 1), (1, 2), (2, 0)], win_blobs_3, slots, ts, 4, 22, allow_straight=True)
    c021, _, _ = vp.score_permutation_opt([(0, 2), (2, 1), (1, 0)], win_blobs_3, slots, ts, 4, 22, allow_straight=True)
    assert c012 < c021 - 0.03, f"3-cycle failed: c012={c012:.4f} vs c021={c021:.4f}"

    # 3. Straight-line swap (lo=0.0): (0 <-> 1)
    win_blobs_lin = []
    for t in ts:
        s = np.clip(t / 26.0, 0.0, 1.0)
        p0, _ = vp._arc_points(slots[0], slots[1], s, 0.0)
        p1, _ = vp._arc_points(slots[1], slots[0], s, 0.0)
        win_blobs_lin.append([(p0, 90), (p1, 90), (slots[2], 90), (slots[3], 90)])
    c_lin, _, _ = vp.score_permutation_opt([(0, 1), (1, 0)], win_blobs_lin, slots, ts, 4, 22, allow_straight=True)
    assert c_lin < 0.025, f"straight-line swap cost too high: {c_lin:.4f}"
    print("ok test_synthetic_swap_permutations")


def test_split_long_window():
    """Verify back-to-back disjoint swaps AND zero-bridged same-slot swaps are cleanly split."""
    src = np.arange(0, 64, 2)
    M = 4
    empty = np.zeros((len(src), M), dtype=bool)
    # Disjoint back-to-back
    empty[2:12, 0] = True
    empty[2:12, 1] = True
    empty[12:24, 2] = True
    empty[12:24, 3] = True
    parts = vp._split_long_window(np.arange(2, 24), src, empty, M)
    assert len(parts) == 2, f"expected 2 disjoint split windows, got {len(parts)}"

    # Same-slot back-to-back bridged by a 1-frame off_slot_any (0 empty at idx 13)
    empty2 = np.zeros((len(src), M), dtype=bool)
    empty2[2:13, 0] = True
    empty2[2:13, 1] = True
    empty2[14:26, 0] = True
    empty2[14:26, 1] = True
    parts2 = vp._split_long_window(np.arange(2, 26), src, empty2, M)
    assert len(parts2) == 2, f"expected 2 same-slot zero-bridge split windows, got {len(parts2)}"
    print("ok test_split_long_window")


def test_unseen_color_unbiased_vlm_trigger():
    """Verify unseen cube colors trigger VLM and candidate dicts omit biased geo_colour_hint."""
    cubes = [
        SimpleNamespace(xy=np.array([-0.1, 0.0]), top=0.04, bbox=[10, 10, 30, 30], colour={"name": "yellow", "rgb": [230, 220, 20]}),
        SimpleNamespace(xy=np.array([0.1, 0.0]), top=0.04, bbox=[50, 10, 70, 30], colour={"name": "red", "rgb": [220, 20, 20]}),
    ]
    captured = {}

    class DummySheet:
        effort = "high"

        def ask(self, q, candidates, current, **kw):
            captured["candidates"] = candidates
            return SimpleNamespace(ok=True, ids=[1], confidence="high", reason="yellow cube", latency=0.1)

    idx, unc, info = vp.match_cube_to_color(cubes, [], "yellow", False, DummySheet(), np.zeros((64, 64, 3), dtype=np.uint8), lambda *_: None)
    assert idx == 0 and not unc and info["route"] == "model", f"unexpected unseen color result: {idx}, {unc}, {info}"
    assert any("unseen_color" in r for r in info["trigger_reasons"])
    assert all("geo_colour_hint" not in c for c in captured["candidates"]), f"biased hint present: {captured}"
    print("ok test_unseen_color_unbiased_vlm_trigger")


def test_cube_premise_debounce():
    """Verify TargetCubePresent requires 2 consecutive misses (resists single-frame depth noise)."""
    class DummyFDS:
        W = 64
        H = 64

        def project(self, xyz):
            return 32, 32

        def xyz(self, depth):
            pts = np.zeros((64, 64, 3), dtype=np.float64)
            pts[..., 2] = depth
            return pts, np.ones((64, 64), dtype=bool)

    field = SimpleNamespace(stage_name=lambda: "pick", cube_xy=np.array([0.0, 0.0]), fds=DummyFDS())
    prem = vp.TargetCubePresent(field)
    obs_miss = SimpleNamespace(p=np.array([0.2, 0.2, 0.4]), depth=np.full((64, 64), 0.002))
    obs_hit = SimpleNamespace(p=np.array([0.2, 0.2, 0.4]), depth=np.full((64, 64), 0.040))
    assert prem.check(obs_miss, 5).verdict == pr.OK, "single depth glitch should not immediately break"
    assert prem.check(obs_hit, 10).verdict == pr.OK
    assert prem.check(obs_miss, 15).verdict == pr.OK
    assert prem.check(obs_miss, 20).verdict == pr.BROKEN, "two consecutive misses must trigger BROKEN"
    print("ok test_cube_premise_debounce")


if __name__ == "__main__":
    test_instruction_parser()
    test_synthetic_swap_permutations()
    test_split_long_window()
    test_unseen_color_unbiased_vlm_trigger()
    test_cube_premise_debounce()
    print("ALL VPO UNIT TESTS PASSED")
