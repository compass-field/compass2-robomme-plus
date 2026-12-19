"""Unit tests for PickHighlight Tier-3 task field (tasks/ph_plus.py)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks import registry, ph_plus, plus_geo  # noqa: E402


def _make_obj(oid, xy, top=0.04, area=0.0018, color="red", sat=0.95, val=0.8, achromatic=False):
    return plus_geo.GeoObject(
        id=oid, xy=list(xy), top=top, area=area, length=0.05, width=0.05, yaw=0.0,
        shape="box", kind="object", n_cells=100, pixel=[128.0, 128.0], bbox=[120, 120, 136, 136],
        n_pixels=100, colour={"name": color, "rgb": [200, 0, 0], "h": 0.0, "s": sat, "v": val, "achromatic": achromatic},
    )


def test_registry_entry():
    spec = registry.get("PickHighlight")
    assert spec.name == "PickHighlight"
    assert spec.build_plus == "tasks.ph_plus:build_plus"
    assert spec.robot == "gripper"


def test_classify_scene_button_and_cubes():
    btn = _make_obj(1, [-0.18, 0.05], top=0.033, area=0.0050, color="grey", sat=0.0, val=0.72, achromatic=True)
    c1 = _make_obj(2, [-0.10, -0.10], color="red")
    c2 = _make_obj(3, [0.02, 0.08], color="green")
    c3 = _make_obj(4, [-0.05, 0.12], color="blue")
    sc = plus_geo.Scene([btn, c1, c2, c3], [], (0.0, 0.0, 0.0), 0.9, [])
    b, cubes = ph_plus._classify_scene(sc)
    assert b is not None and b.id == 1
    assert [c.id for c in cubes] == [2, 3, 4]


def test_state_machine_basic_flow(tmp_path):
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    depth = np.full((256, 256), 500, dtype=np.int16)
    ext = np.array([[0.0, 1.0, 0.0, 0.0], [0.8944272, 0.0, -0.4472136, -0.0894426], [-0.4472138, 0.0, -0.8944272, 0.4919350]])
    ctx = SimpleNamespace(
        out=tmp_path,
        instruction="first press the button, then pick up all cubes that have been highlighteted with white areas on the table",
        reset={"rgb": rgb, "depth": depth, "extrinsic": ext, "intrinsics": None, "joints": np.zeros(7), "eef": np.zeros(6), "finger": 0.04},
        opts={"max_model_calls": 2},
        log=lambda _m: None,
    )
    btn = {"xy": [-0.20, 0.0], "top": 0.033, "bbox": [100, 100, 120, 120]}
    cubes = [
        {"id": 1, "xy": [-0.05, -0.10], "top": 0.04, "color": "red", "bbox": [80, 120, 96, 136]},
        {"id": 2, "xy": [-0.05, 0.10], "top": 0.04, "color": "blue", "bbox": [160, 120, 176, 136]},
    ]
    fld = ph_plus.PickHighlightField(ctx, btn, cubes)
    assert fld.phase == "hover_button"
    # Simulate highlight detection on cube 1
    fld.hi_max_scores = [[220, 8], [5, 1]]
    fld.hi_frames_seen = 4
    o = SimpleNamespace(
        step=14, p=np.array([-0.20, 0.0, 0.145]), rpy=np.zeros(3), q=np.zeros(7),
        finger=0.04, cmd_gripper=1.0, rgb=rgb, wrist=rgb, depth=depth, extrinsic=ext,
        wrist_depth=None, wrist_extrinsic=None, wrist_K=None,
    )
    fld.update(o)
    assert fld.hi_finalized
    assert fld.target_indices == [0]
    assert fld.phase == "press_button"
    fp = fld.forced_plan(o)
    assert fp is not None and "press button" in fp["name"]
    led = fld.ledger()
    assert led["target_ids"] == [1]
