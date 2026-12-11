"""Unit tests for VideoRepick task helpers (no simulator, no model)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import plus_geo as pg, registry  # noqa: F401
from tasks.videorepick_plus import FixedSetTracker, VideoRepickField, merge_splits, parse_repeats


def _obj(oid, xy, area=0.001, col="green", kind="object"):
    return pg.GeoObject(
        id=oid, xy=list(xy), top=0.04, area=area, length=0.04, width=0.04, yaw=0.0,
        shape="irregular", kind=kind, n_cells=10, pixel=[0.0, 0.0], bbox=[0, 0, 5, 5],
        n_pixels=10, colour={"name": col, "achromatic": False},
    )


def test_parse_repeats():
    assert parse_repeats("pick up the same cube again, finally press the button") == 1
    assert parse_repeats("pick up and place down the same object twice") == 2
    assert parse_repeats("pick up the same block for three times") == 3
    assert parse_repeats("pick up the same block 4 times") == 4


def test_merge_splits():
    a = _obj(1, [0.00, 0.00], area=0.0005)
    b = _obj(2, [0.02, 0.00], area=0.0005)
    c = _obj(3, [0.10, 0.10], area=0.0010)
    merged = merge_splits([a, b, c], expected_area=0.0010)
    assert len(merged) == 2
    assert any(abs(o.xy[0] - 0.01) < 1e-6 and abs(o.area - 0.001) < 1e-6 for o in merged)


def test_fixed_set_tracker_clean_and_merge():
    tr = FixedSetTracker(expected_area=0.001)
    tr.init([_obj(1, [0.0, 0.0]), _obj(2, [0.1, 0.0])], t=0)
    for k in range(1, 10):
        tr.step([_obj(1, [0.004 * k, 0.0]), _obj(2, [0.1 - 0.004 * k, 0.0])], t=k)
    assert tr.tracks[1]["miss"] == 0 and tr.tracks[1]["ambig"] == {1}
    # Simulate a double-sized merge at step 10
    tr.step([_obj(1, [0.05, 0.0], area=0.0020)], t=10)
    assert tr.tracks[1]["ambig"] == {1, 2}
    assert np.allclose(tr.tracks[1]["init_xy"], [0.0, 0.0])




class _DummyCtx:
    def __init__(self):
        self.opts = {"reserve_steps": 140}
        self.step_limit = 900
        self.max_calls = 4
        self.trace = None
        self.log = lambda msg: None


class _DummyObs:
    def __init__(self, p, finger, step=1):
        self.p = np.asarray(p, dtype=float)
        self.finger = float(finger)
        self.step = int(step)
        self.rgb = None
        self.wrist = None
        self.q = np.zeros(7)


def test_field_gripper_and_finger_separation():
    from tasks import answer_sheet as asr
    sheet = asr.AnswerSheet(max_calls=4, max_seconds=10.0, timeout=10, retries=0)
    f = VideoRepickField(
        _DummyCtx(), target_xy=[0.0, 0.0], non_targets=[[0.1, 0.1]], button_xy=[-0.2, 0.0],
        tall_obs=[], exp_area=0.001, num_repeats=2, sheet=sheet, key_frames=[], uncertain=False,
    )
    # Pregrasp and retreat must force gripper open (+1.0)
    f._set_phase("pregrasp")
    assert f.gripper(_DummyObs([0.0, 0.0, 0.03], 0.04), -1.0) == 1.0
    f._set_phase("retreat")
    assert f.gripper(_DummyObs([0.0, 0.0, 0.03], 0.04), -1.0) == 1.0
    # Holding a wide block (f=0.026) during pick must clamp closed above 0.042 and NOT immediately release in put_down
    f._set_phase("pick")
    f.descended = True
    assert f.gripper(_DummyObs([0.0, 0.0, 0.06], 0.026), 1.0) == -1.0
    for k in range(1, 5):
        f.update(_DummyObs([0.0, 0.0, 0.075], 0.026, step=k))
    assert f.phase == "put_down"
    # With grasp_finger=0.026, release threshold is max(0.033, 0.034) = 0.034: f=0.026 must NOT release!
    for k in range(5, 9):
        f.update(_DummyObs([0.0, 0.0, 0.03], 0.026, step=k))
    assert f.phase == "put_down"
    # Opening fingers to 0.039 for 3 steps transitions to retreat
    for k in range(9, 12):
        f.update(_DummyObs([0.0, 0.0, 0.03], 0.039, step=k))
    assert f.phase == "retreat"



def test_pick_latch_and_press_button_forced_plan():
    from tasks import answer_sheet as asr
    sheet = asr.AnswerSheet(max_calls=4, max_seconds=10.0, timeout=10, retries=0)
    f = VideoRepickField(
        _DummyCtx(), target_xy=[0.0, 0.0], non_targets=[], button_xy=[-0.2, 0.0],
        tall_obs=[], exp_area=0.001, num_repeats=1, sheet=sheet, key_frames=[], uncertain=False,
    )
    f._set_phase("pick")
    f.descended = True
    f.update(_DummyObs([0.0, 0.0, 0.045], 0.021, step=1))
    assert f.pick_latched is True
    # Even if z dips briefly below 0.040 during chunk, pick_latched keeps gripper clamped closed
    assert f.gripper(_DummyObs([0.0, 0.0, 0.025], 0.021, step=2), 1.0) == -1.0
    # press_button_contact emits smoothly interpolated press_button_down after 25 steps
    f._set_phase("press_button_contact")
    for k in range(3, 28):
        f.update(_DummyObs([0.0, 0.0, 0.12], 0.0, step=k))
    fp = f.forced_plan(_DummyObs([0.0, 0.0, 0.12], 0.0, step=28))
    assert fp is not None and fp["name"] == "press_button_down" and fp["points"][-1][2] <= 0.010



def test_transit_z_and_tall_occlusion_guard():
    from tasks import answer_sheet as asr
    from tasks.premises import UNKNOWN
    from tasks.videorepick_plus import TargetStillThere
    sheet = asr.AnswerSheet(max_calls=4, max_seconds=10.0, timeout=10, retries=0)
    # Tall wall behind target at x=+0.20 must NOT inflate pick/button transit_z above 0.15
    f = VideoRepickField(
        _DummyCtx(), target_xy=[0.03, -0.04], non_targets=[], button_xy=[-0.16, -0.01],
        tall_obs=[{"xy": [0.20, 0.00], "half_x": 0.05, "half_y": 0.05, "top": 0.30}],
        exp_area=0.001, num_repeats=2, sheet=sheet, key_frames=[], uncertain=False,
    )
    assert f._transit_z(0.03, -0.04) <= 0.16
    assert f._transit_z(-0.16, -0.01) <= 0.16
    # Tall wall directly on path to target MUST raise transit_z above top+0.05
    f2 = VideoRepickField(
        _DummyCtx(), target_xy=[0.08, 0.02], non_targets=[], button_xy=[-0.16, 0.00],
        tall_obs=[{"xy": [0.02, 0.02], "half_x": 0.05, "half_y": 0.05, "top": 0.30}],
        exp_area=0.001, num_repeats=2, sheet=sheet, key_frames=[], uncertain=False,
    )
    assert f2._transit_z(0.08, 0.02) >= 0.34
    # Front-camera ray from [0.30, 0, 0.40] to [0.03, -0.03, 0.02] hits tall wall at [0.20, 0.00, top=0.30]
    tst = TargetStillThere(f)
    E_front = np.array([[0.0, -1.0, 0.0, 0.0], [-0.8, 0.0, -0.6, 0.0], [0.6, 0.0, -0.8, 0.5]], dtype=float)
    # Use exact C = [0.30, 0, 0.40]: t = -R @ C
    R = np.array([[0.0, 1.0, 0.0], [0.8, 0.0, -0.6], [-0.6, 0.0, -0.8]], dtype=float)
    # Keep det(R)=1, rows unit: check C = -R.T @ t -> t = -R @ [0.3, 0, 0.4]
    E_front = np.hstack([R, (-R @ np.array([0.3, 0.0, 0.4]))[:, None]])
    obs = _DummyObs([-0.25, 0.0, 0.25], 0.04)
    obs.extrinsic = E_front
    obs.depth = np.full((256, 256), 1000.0)
    obs.wrist_depth = None
    obs.wrist_extrinsic = None
    obs.wrist_K = None
    obs.rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    chk = tst.check(obs, step=10)
    assert chk.verdict == UNKNOWN




def test_thin_limb_grasp_and_empty_transient():
    from tasks import answer_sheet as asr
    sheet = asr.AnswerSheet(max_calls=4, max_seconds=10.0, timeout=10, retries=0)
    f = VideoRepickField(
        _DummyCtx(), target_xy=[0.0, 0.0], non_targets=[], button_xy=[-0.2, 0.0],
        tall_obs=[], exp_area=0.001, num_repeats=2, sheet=sheet, key_frames=[], uncertain=False,
    )
    # Thin crescent/star limb pinch (f=0.0084) settles in grasp_close -> pick (latched) -> put_down -> retreat
    f._set_phase("grasp_close")
    for k, fin in enumerate([0.040, 0.0204, 0.0094, 0.0084, 0.0084, 0.0084, 0.0084], start=1):
        f.update(_DummyObs([0.0, 0.0, 0.022], fin, step=k))
        if f.phase == "pick":
            break
    assert f.phase == "pick" and f.pick_latched is True and f.descended is True
    assert f.gripper(_DummyObs([0.0, 0.0, 0.030], 0.0084, step=10), 1.0) == -1.0
    for k in range(11, 15):
        f.update(_DummyObs([0.0, 0.0, 0.065], 0.0084, step=k))
    assert f.phase == "put_down" and abs(f.grasp_finger - 0.0084) < 1e-6
    assert f.gripper(_DummyObs([0.0, 0.0, 0.080], 0.0084, step=15), 1.0) == -1.0
    for k in range(16, 19):
        f.update(_DummyObs([0.0, 0.0, 0.030], 0.038, step=k))
    assert f.phase == "retreat"

    # Empty-air closing transient in grasp_close (0.040 -> 0.0204 -> 0.0085 -> 0.0012 -> 0.0) must NOT latch
    f._set_phase("grasp_close")
    for k, fin in enumerate([0.040, 0.0204, 0.0085, 0.0012, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], start=20):
        f.update(_DummyObs([0.0, 0.0, 0.022], fin, step=k))
    assert f.phase == "pick" and f.pending_reacquire is True and f.pick_latched is False

    # Empty-air close in pick followed by rebound opening must NOT falsely clamp -1.0 or complete pick
    f._set_phase("pick")
    f.descended = True
    for k, fin in enumerate([0.040, 0.0204, 0.0085, 0.0012, 0.0], start=40):
        f.update(_DummyObs([0.0, 0.0, 0.058], fin, step=k))
    assert f.phase == "pick" and f.empty_close_seen is True and f.pick_latched is False
    # Rebound opening through 0.016 must NOT override +1.0 back to -1.0
    assert f.gripper(_DummyObs([0.0, 0.0, 0.058], 0.016, step=46), 1.0) == 1.0
    f.update(_DummyObs([0.0, 0.0, 0.058], 0.036, step=47))
    assert f.phase == "pregrasp"




def test_hue_safe_target_colour_and_best_guess():
    from tasks import answer_sheet as asr
    from tasks.videorepick_plus import TargetStillThere, _select_target_colour
    # Monochrome purple stars under moving magenta light patches (hue 258..286 deg) -> must NOT set target_colour
    def _hobj(oid, xy, name, h):
        o = _obj(oid, xy, col=name)
        o.colour = {"name": name, "h": h, "s": 0.6, "v": 0.9, "achromatic": False}
        return o
    mono = [_hobj(1, [0.0, 0.0], "purple", 270.0), _hobj(2, [0.1, 0.0], "magenta", 286.0), _hobj(3, [-0.1, 0.1], "blue", 258.0)]
    assert _select_target_colour(mono, mono[0]) == (None, None)
    # Truly multi-colour objects (red/green/blue, >= 100 deg apart) -> sets target_colour and target_hue
    multi = [_hobj(1, [0.0, 0.0], "red", 4.0), _hobj(2, [0.1, 0.0], "green", 122.0), _hobj(3, [-0.1, 0.1], "blue", 220.0)]
    tc, th = _select_target_colour(multi, multi[0])
    assert tc == "red" and abs(th - 4.0) < 1e-6
    # Empty novel + target_colour=None in best_guess must stay cleanly (never raise ValueError on min([]))
    sheet = asr.AnswerSheet(max_calls=4, max_seconds=10.0, timeout=10, retries=0)
    f = VideoRepickField(
        _DummyCtx(), target_xy=[0.0, 0.0], non_targets=[[0.1, 0.0]], button_xy=[-0.2, 0.0],
        tall_obs=[], exp_area=0.001, num_repeats=1, sheet=sheet, key_frames=[], uncertain=False,
    )
    tst = TargetStillThere(f)
    class _W:
        frames = []
    res = tst.best_guess(_W())
    assert res.decided and res.how == "best_guess:stay" and np.allclose(res.value["target_xy"], [0.0, 0.0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
