import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import plus_geo as pg
from tasks import registry
from tasks import px_plus as px


def test_registry():
    spec = registry.get("PickXtimes")
    assert spec.name == "PickXtimes"
    assert spec.skill == "px"
    print("ok test_registry")


def test_parse_instruction():
    c, n, ok, _ = px.parse_instruction("pick up the green cube and place it on the target, repeating this pick-and-place action eight times, then press the button to stop.")
    assert ok and c == "green" and n == 8
    c, n, ok, _ = px.parse_instruction("pick up the blue cube and place it on the target, then press the button to stop")
    assert ok and c == "blue" and n == 1
    c, n, ok, _ = px.parse_instruction("pick up the yellow cube and place it on the target, repeating this action 12 times, then press the button to stop")
    assert ok and c == "yellow" and n == 12
    c, n, ok, _ = px.parse_instruction("do something weird")
    assert not ok
    print("ok test_parse_instruction")


def _geo(i, xy, top, area_cm2, colour, split=""):
    return pg.GeoObject(
        id=i, xy=list(xy), top=top, area=area_cm2 * 1e-4, length=0.04, width=0.04,
        yaw=0.0, shape="round", kind="object", n_cells=100, pixel=[100, 100],
        bbox=[90, 90, 110, 110], n_pixels=100,
        colour={"name": colour, "rgb": [0, 0, 0], "h": 0, "s": 1, "v": 1, "achromatic": False},
        split=split, edge=False,
    )


def test_classify_scene():
    sc = pg.Scene(
        objects=[
            _geo(1, [0.0, 0.0], 0.008, 49.0, "purple"),
            _geo(2, [-0.2, 0.0], 0.033, 50.0, "grey"),
            _geo(3, [0.1, 0.1], 0.040, 19.0, "green"),
            _geo(4, [0.1, -0.1], 0.040, 19.0, "red"),
        ],
        dropped=[], plane=(0, 0, 0), plane_inliers=0.9, warnings=[],
    )
    cls = px.classify_scene(sc, "green")
    assert len(cls["targets"]) == 1 and cls["targets"][0].id == 1
    assert len(cls["buttons"]) == 1 and cls["buttons"][0].id == 2
    assert len(cls["cubes"]) == 2
    assert len(cls["matching"]) == 1 and cls["matching"][0].id == 3
    print("ok test_classify_scene")


def test_moving_target_tracker():
    # Circular orbit radius 0.10, omega = 0.05 rad/step
    r, w = 0.10, 0.05
    tr = px.TargetTracker(np.array([r, 0.0]))
    for t in range(1, 35):
        xy = np.array([r * np.cos(w * t), r * np.sin(w * t)])
        sc = pg.Scene(objects=[_geo(1, xy, 0.008, 49.0, "purple")], dropped=[], plane=(0, 0, 0), plane_inliers=0.9, warnings=[])
        tr.update(t, sc, np.array([0.0, 0.0, 0.4]), held_cube=True, cube_xy=None)
    assert tr.is_moving
    pred = tr.predict(6)
    true_xy = np.array([r * np.cos(w * (34 + 6)), r * np.sin(w * (34 + 6))])
    err = float(np.linalg.norm(pred - true_xy))
    assert err < 0.02, f"prediction error too large: {err}"
    snapped = tr.snap_to_orbit(np.array([r + 0.035, 0.0]))
    assert abs(float(np.linalg.norm(snapped)) - r) < 0.005, f"snap failed: {snapped}"
    print(f"ok test_moving_target_tracker (err={err:.4f}m)")


def test_fresh_bumps_per_stage():
    # Verify bumps are never shared across stages
    class DummyCtx:
        instruction = "pick up the green cube and place it on the target, then press the button to stop"
        step_limit = 1000
        opts = {"max_model_calls": 4, "reserve_steps": 150}
        out = Path("/tmp/dummy_px_test")
        def log(self, m): pass
        def trace(self, d): pass
        calls = []
    from tasks import answer_sheet as asr, plus_retry as pr
    f = px.PickXtimesField(
        DummyCtx(), "green", 1, [0.1, 0.1], [0.0, 0.0], [-0.2, 0.0], [[0.1, -0.1]],
        asr.AnswerSheet(broker=None), pr.FallbackLadder()
    )
    b1 = f.stage().bumps
    f._set_phase("place")
    b2 = f.stage().bumps
    assert b1[0] is not b2[0]
    print("ok test_fresh_bumps_per_stage")


if __name__ == "__main__":
    test_registry()
    test_parse_instruction()
    test_classify_scene()
    test_moving_target_tracker()
    test_fresh_bumps_per_stage()


def test_field_state_machine():
    from dataclasses import dataclass
    @dataclass
    class FakeObs:
        step: int
        p: np.ndarray
        q: np.ndarray
        finger: float
        cmd_gripper: float
        rgb: np.ndarray
        wrist: np.ndarray
        depth: np.ndarray
        extrinsic: np.ndarray
        wrist_depth: np.ndarray = None
        wrist_extrinsic: np.ndarray = None
        wrist_K: np.ndarray = None
        rpy: object = None

    class DummyCtx:
        instruction = "pick up the green cube and place it on the target, then press the button to stop"
        step_limit = 1000
        opts = {"max_model_calls": 4, "reserve_steps": 150}
        out = Path("/tmp/dummy_px_test")
        def log(self, m): pass
        def trace(self, d): pass
        calls = []

    from tasks import answer_sheet as asr, plus_retry as pr
    f = px.PickXtimesField(
        DummyCtx(), "green", 1, [0.1, 0.1], [0.0, 0.0], [-0.2, 0.0], [[0.1, -0.1]],
        asr.AnswerSheet(broker=None), pr.FallbackLadder()
    )
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    depth = np.full((256, 256), 500, dtype=np.int16)
    ext = np.eye(3, 4)
    q = np.zeros(7)
    # Prevent actual pg.detect from running slowly in unit test by priming cache
    f._last_scene = pg.Scene([], [], (0, 0, 0), 0.9, [])
    f._last_scene_step = 1
    o1 = FakeObs(1, np.array([0.1, 0.1, 0.08]), q, 0.020, -1.0, rgb, rgb, depth, ext)
    f.update(o1)
    assert f.phase == "place", f"expected place, got {f.phase}"
    for st in range(2, 8):
        f._last_scene_step = st
        f.update(FakeObs(st, np.array([0.05, 0.05, 0.12]), q, 0.020, -1.0, rgb, rgb, depth, ext))
    f._last_scene_step = 8
    o3 = FakeObs(8, np.array([0.0, 0.0, 0.045]), q, 0.038, 1.0, rgb, rgb, depth, ext)
    f.update(o3)
    assert f.phase == "retreat", f"expected retreat, got {f.phase}"
    f._last_scene_step = 9
    o4 = FakeObs(9, np.array([0.0, 0.0, 0.118]), q, 0.039, 1.0, rgb, rgb, depth, ext)
    f.update(o4)
    assert f.phase == "button", f"expected button, got {f.phase}"
    assert f.ledger()["cycle"] == "1/1"
    print("ok test_field_state_machine")

test_field_state_machine()


def test_fresh_bumps_clear_xy():
    from pathlib import Path
    from tasks import answer_sheet as asr, plus_retry as pr

    class DummyCtx:
        instruction = "pick up the red cube and place it on the target, then press the button to stop"
        step_limit = 1000
        opts = {"max_model_calls": 4, "reserve_steps": 150}
        out = Path("/tmp/dummy_px_test2")
        def log(self, m): pass
        def trace(self, d): pass
        calls = []

    f = px.PickXtimesField(
        DummyCtx(), "red", 1, [0.0, 0.0], [0.15, 0.0], [-0.2, 0.0],
        [[0.015, 0.0], [0.045, 0.0], [0.15, 0.15]],
        asr.AnswerSheet(broker=None), pr.FallbackLadder(),
    )
    bumps = f._fresh_bumps(exclude="target_cube", clear_xy=np.array([0.0, 0.0]))
    names = {b.name: b for b in bumps}
    assert "non_target_0" not in names  # d=0.015 < 0.026 skipped
    assert names["non_target_1"].half[0] < 0.042  # shrunk for d=0.045
    assert np.isclose(names["non_target_2"].half[0], 0.042)
    print("ok test_fresh_bumps_clear_xy")


test_fresh_bumps_clear_xy()


def test_target_tracker_stationary_occlusion_guard():
    t = px.TargetTracker([0.0, -0.1])
    # Single small split object far from anchor during stationary mode must NOT mark is_moving
    far_small = pg.GeoObject(
        id=9, xy=[-0.2, -0.05], top=0.01, area=0.0025, length=0.06, width=0.06, yaw=0.0,
        shape="irregular", kind="object", n_cells=150, pixel=[100, 80], bbox=[90, 70, 110, 90],
        n_pixels=150, colour={"name": "grey"}, split="level", edge=False,
    )
    sc = pg.Scene([far_small], [], (0, 0, 0), 0.9, [])
    for step in range(1, 12):
        t.update(step, sc, np.array([0.0, -0.1, 0.12]), held_cube=True, cube_xy=None)
    assert not t.is_moving, "stationary target falsely triggered is_moving from small occluded split"
    print("ok test_target_tracker_stationary_occlusion_guard")


test_target_tracker_stationary_occlusion_guard()


def test_pick_lift_dip_and_release_retreat():
    from dataclasses import dataclass
    from tasks import answer_sheet as asr, plus_retry as pr

    @dataclass
    class FakeObs:
        step: int
        p: np.ndarray
        q: np.ndarray
        finger: float
        cmd_gripper: float
        rgb: np.ndarray
        wrist: np.ndarray
        depth: np.ndarray
        extrinsic: np.ndarray
        wrist_depth: np.ndarray = None
        wrist_extrinsic: np.ndarray = None
        wrist_K: np.ndarray = None
        rpy: object = None

    class DummyCtx:
        instruction = "pick up the green cube and place it on the target, then press the button to stop"
        step_limit = 1000
        opts = {"max_model_calls": 4, "reserve_steps": 150}
        out = Path("/tmp/dummy_px_test3")
        def log(self, m): pass
        def trace(self, d): pass
        calls = []

    f = px.PickXtimesField(
        DummyCtx(), "green", 2, [0.08, 0.0], [0.08, 0.0], [-0.2, 0.0], [[0.1, -0.1]],
        asr.AnswerSheet(broker=None), pr.FallbackLadder(),
    )
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    depth = np.full((256, 256), 500, dtype=np.int16)
    ext = np.eye(3, 4)
    q = np.zeros(7)
    f._last_scene = pg.Scene([], [], (0, 0, 0), 0.9, [])
    # Simulate lifting cube to z=0.068 (<0.078) then dipping to z=0.061
    for st, z in [(1, 0.025), (2, 0.055), (3, 0.068)]:
        f._last_scene_step = st
        ev = f.update(FakeObs(st, np.array([0.08, 0.0, z]), q, 0.020, -1.0, rgb, rgb, depth, ext))
        assert ev == []
    f._last_scene_step = 4
    ev = f.update(FakeObs(4, np.array([0.08, 0.0, 0.061]), q, 0.020, -1.0, rgb, rgb, depth, ext))
    assert any("lift dip" in e for e in ev), f"expected lift dip event, got {ev}"
    assert f.stage_changed(), "stage_changed must clear descending policy chunk immediately"
    fp = f.forced_plan(None)
    assert fp is not None and fp["name"] == "lift_held"
    assert all(g == -1.0 for g in fp["grippers"]), "lift_held must never open gripper"
    assert fp["points"][-1, 2] >= 0.115

    # Verify release_and_retreat settles closed, opens >=6 steps, and climbs >=0.135
    rp = f._make_release_retreat_plan(np.array([0.08, 0.0]), start_p=np.array([0.08, 0.0, 0.118]), n_desc=6)
    assert rp["grippers"][:6] == [-1.0] * 6
    assert rp["grippers"][6:12] == [1.0] * 6
    assert rp["points"][-1, 2] >= 0.135
    print("ok test_pick_lift_dip_and_release_retreat")


test_pick_lift_dip_and_release_retreat()
