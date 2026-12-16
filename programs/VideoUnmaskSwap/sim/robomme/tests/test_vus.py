#!/usr/bin/env python3
"""Unit tests for VideoUnmaskSwap perception, tracking, wrist-dump export, and field invariants (NumPy-only)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plus_episode
from tasks import vus_perception as vp
from tasks import registry, vus_plus


def test_parse_instruction():
    # Original 1-pick
    g, unc, _ = vp.parse_instruction("watch the video carefully, then pick up the container hiding the red cube")
    assert not unc and len(g) == 1 and g[0].color == "red" and not g[0].pick_all
    # Original 2-pick
    g, unc, _ = vp.parse_instruction("watch the video carefully, then pick up the container hiding the green cube, finally pick up another container hiding the blue cube")
    assert not unc and [x.color for x in g] == ["green", "blue"]
    # Plus Ep0 plural multi-pick
    g, unc, _ = vp.parse_instruction("Watch the video carefully, then pick up the container hiding the red cube, followed by all containers hiding green cubes, and finally the one hiding the blue cube.")
    assert not unc and [(x.color, x.pick_all) for x in g] == [("red", False), ("green", True), ("blue", False)]
    # Plus unseen colors + complex phrasing flags uncertain
    g, unc, _ = vp.parse_instruction("Watch the video carefully, then pick up all containers except the orange cube.")
    assert unc, "complex negation should flag uncertain for VLM"
    print("ok test_parse_instruction")


def test_classify_rgb_fine():
    cases = [
        ([231, 3, 3], "red"),
        ([231, 160, 4], "orange"),
        ([231, 231, 8], "yellow"),
        ([6, 231, 6], "green"),
        ([7, 7, 231], "blue"),
        ([176, 81, 214], "purple"),
        ([222, 222, 222], "white"),
        ([53, 53, 53], "black"),
        ([130, 130, 130], "gray"),
        ([10, 220, 220], "cyan"),
    ]
    for rgb, want in cases:
        got, margin, _ = vp.classify_rgb_fine(rgb)
        assert got == want, f"rgb={rgb}: got {got}, want {want}"
        assert margin > 0.05
    print("ok test_classify_rgb_fine")


def test_write_layout_dump_wrist():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "ep0"
        rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        dep = np.full((64, 64), 500, dtype=np.int16)
        ext = plus_episode.FRONT_EXTRINSIC.copy()
        K = np.array([[32, 0, 32], [0, 32, 32], [0, 0, 1]], dtype=np.float32)
        mk = lambda idx: {
            "rgb": rgb, "depth": dep, "extrinsic": ext, "intrinsics": K,
            "wrist": rgb, "wrist_depth": dep, "wrist_extrinsic": ext, "wrist_intrinsics": K,
            "eef": np.zeros(6), "joints": np.zeros(7), "finger": 0.04, "src_index": idx,
        }
        plus_episode.write_layout_dump(d, [mk(0), mk(1)], mk(2), "test goal", task="VideoUnmaskSwap")
        assert (d / "demo.npz").exists()
        assert (d / "demo_wrist.npz").exists()
        w = np.load(d / "demo_wrist.npz")
        assert w["rgb"].shape == (3, 64, 64, 3)
        assert w["depth"].shape == (3, 64, 64)
        assert w["extrinsic"].shape == (3, 3, 4)
        assert w["intrinsics"].shape == (3, 3)
    print("ok test_write_layout_dump_wrist")


def test_fresh_bumps_per_stage():
    info = {
        "table_z": 0.0, "cont_top": 0.072, "single_area": 200.0,
        "tall_boxes": [(0.20, 0.02, 0.05, 0.30, 0.06, 0.04)],
        "cubes": [
            vp.CubeDetection(1, np.array([-0.1, -0.1]), 0.033, "red", 0.9, [230, 0, 0], [230, 0, 0], "red", "red", ["front"]),
            vp.CubeDetection(2, np.array([-0.1, 0.1]), 0.033, "blue", 0.9, [0, 0, 230], [0, 0, 230], "blue", "blue", ["front"]),
        ],
        "cover_dets": [],
    }
    tr = vp.ContainerTracker(info)
    # Mock ctx
    obs0 = type("O", (), {"p": np.array([-0.06, 0.0, 0.52])})()
    ep0 = type("E", (), {"obs": obs0})()
    ctx = type("C", (), {"log": lambda m: None, "trace": lambda d: None, "step_limit": 800, "opts": {}, "episode": ep0})()
    from tasks.plus_retry import FallbackLadder
    f = vus_plus.VideoUnmaskSwapField(ctx, tr, [{"color": "red", "pick_all": False, "tids": [0]}, {"color": "blue", "pick_all": False, "tids": [1]}], {}, FallbackLadder())
    b1 = f._make_bumps(exclude_tid=0)
    b2 = f._make_bumps(exclude_tid=0)
    assert len(b1) == 2 and len(b2) == 2
    assert all(x is not y for x, y in zip(b1, b2)), "Bump instances must NEVER be shared!"
    print("ok test_fresh_bumps_per_stage")


if __name__ == "__main__":
    test_parse_instruction()
    test_classify_rgb_fine()
    test_write_layout_dump_wrist()
    test_fresh_bumps_per_stage()
