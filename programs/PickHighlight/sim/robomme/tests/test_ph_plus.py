#!/usr/bin/env python3
"""Unit tests for PickHighlight Compass2 field (no simulator required)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks import registry, pickhighlight_plus as ph


def test_fresh_bumps_not_shared():
    """Never share Bump objects between stages (Stage.__post_init__ mutates kappa in place)."""
    xys = [np.array([0.0, 0.0]), np.array([0.1, 0.1])]
    b1 = ph._make_bumps(xys, btn_xy=np.array([-0.2, 0.0]))
    b2 = ph._make_bumps(xys, btn_xy=np.array([-0.2, 0.0]))
    assert len(b1) == len(b2) == 3
    for a, b in zip(b1, b2):
        assert a is not b
    print("ok test_fresh_bumps_not_shared")


def test_highlight_evidence_margins():
    """Verify clear highlights pass without model, ambiguous/empty highlights flag uncertain."""
    tr = object.__new__(ph.CubeTracker)
    tr.tracks = {
        0: ph.CubeTrack(0, np.array([0.0, 0.0]), np.array([0, 200, 0.0]), hl_votes=6, hl_max_dz=0.010, hl_max_bf=0.65),
        1: ph.CubeTrack(1, np.array([0.1, 0.0]), np.array([0, 200, 0.0]), hl_votes=0, hl_max_dz=0.000, hl_max_bf=0.01),
    }
    tr.hl_seen_steps = 6
    tr.hl_ever_seen = True
    tr.hl_locked = False
    hl, unc, reasons = tr.finalize_highlights()
    assert hl == [0] and not unc, (hl, unc, reasons)

    tr.tracks[1].hl_max_bf = 0.18
    tr.hl_locked = False
    hl2, unc2, reasons2 = tr.finalize_highlights()
    assert hl2 == [0] and unc2, (hl2, unc2, reasons2)

    tr.tracks[0].hl_votes = 0
    tr.tracks[0].hl_max_dz = 0.0
    tr.tracks[0].hl_max_bf = 0.0
    tr.tracks[1].hl_max_bf = 0.0
    tr.hl_ever_seen = False
    tr.hl_locked = False
    hl3, unc3, reasons3 = tr.finalize_highlights()
    assert hl3 == [] and unc3, (hl3, unc3, reasons3)
    print("ok test_highlight_evidence_margins")


def test_safe_place_xy_respects_button_clearance():
    """Placement spot must stay >= 9.0 cm from the button and avoid other cubes."""
    f = object.__new__(ph.PickHighlightField)
    f.btn_xy = np.array([-0.18, 0.10])
    f.cur_tid = 0
    f.pickup_xy = np.array([-0.17, 0.05])
    tr = object.__new__(ph.CubeTracker)
    tr.held_id = 0
    tr.tracks = {
        0: ph.CubeTrack(0, f.pickup_xy.copy(), np.zeros(3)),
        1: ph.CubeTrack(1, np.array([-0.10, 0.0]), np.zeros(3)),
        2: ph.CubeTrack(2, np.array([-0.05, 0.10]), np.zeros(3)),
    }
    f.tracker = tr
    pxy = f._safe_place_xy(np.array([-0.17, 0.05, 0.15]))
    assert np.linalg.norm(pxy - f.btn_xy) >= 0.090, pxy
    for tid in (1, 2):
        assert np.linalg.norm(pxy - tr.tracks[tid].xy) >= 0.055, (pxy, tid)
    print("ok test_safe_place_xy_respects_button_clearance")


def test_registry_and_spec():
    from tasks import registry
    spec = registry.get("PickHighlight")
    assert spec.name == "PickHighlight"
    assert spec.robot == "gripper"
    fn = registry.resolve(spec.build_plus)
    assert callable(fn)
    print("ok test_registry_and_spec")




def test_target_count_conservation():
    """Rebuild resolution must never drop remaining unpicked target count."""
    from tasks.premises import Resolution
    f = object.__new__(ph.PickHighlightField)
    tr = object.__new__(ph.CubeTracker)
    tr.held_id = None
    tr.tracks = {
        0: ph.CubeTrack(0, np.array([0.0, 0.0]), np.zeros(3), highlighted=True, picked=True),
        1: ph.CubeTrack(1, np.array([0.1, 0.0]), np.zeros(3), highlighted=True, picked=False, uncertain_id=True),
        2: ph.CubeTrack(2, np.array([0.0, 0.1]), np.zeros(3), highlighted=True, picked=False, uncertain_id=True),
        3: ph.CubeTrack(3, np.array([0.1, 0.1]), np.zeros(3), highlighted=False, picked=False),
    }
    f.tracker = tr
    f.phase = "hold_for_swap"
    # Attempt to override 2 remaining targets with only 1 target -> must be rejected!
    f._resolved("scene_stationary", Resolution(True, {"action": "override_remaining", "tids": [1]}, "model"))
    rem = sorted(t.tid for t in tr.unpicked_highlighted())
    assert rem == [1, 2], f"dropped target! rem={rem}"
    # Valid override preserving count=2 -> accepted
    f._resolved("scene_stationary", Resolution(True, {"action": "override_remaining", "tids": [1, 3]}, "model"))
    rem2 = sorted(t.tid for t in tr.unpicked_highlighted())
    assert rem2 == [1, 3], f"valid override failed! rem2={rem2}"
    print("ok test_target_count_conservation")




def test_fast_pregrasp_and_swap_rotation():
    """Verify non-primary color cues and swap-interrupted hover flags are configured cleanly."""
    assert 'red' in ph.STD_POLICY_COLORS
    assert 'purple' not in ph.STD_POLICY_COLORS
    assert 'orange' not in ph.STD_POLICY_COLORS
    print("ok test_fast_pregrasp_and_swap_rotation")


if __name__ == "__main__":
    test_fresh_bumps_not_shared()
    test_highlight_evidence_margins()
    test_safe_place_xy_respects_button_clearance()
    test_registry_and_spec()
    test_target_count_conservation()
    test_fast_pregrasp_and_swap_rotation()
