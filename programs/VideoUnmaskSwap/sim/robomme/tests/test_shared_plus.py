"""Odd and empty inputs never raise in the shared Plus modules (plus_geo, evidence_check, answer_sheet, plus_retry).

Run: python -m pytest tests/test_shared_plus.py  (or python tests/test_shared_plus.py)
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import plus_geo as pg                     # noqa: E402
from tasks import evidence_check as ec               # noqa: E402
from tasks import answer_sheet as asr                # noqa: E402
from tasks import plus_retry as pr                   # noqa: E402

E_FRONT = np.array([[0, 1, 0, 0], [0.8944272, 0, -0.44721365, -0.08944264], [-0.44721377, 0, -0.8944272, 0.491935]])
Q_HOME = np.array([0, 0.3447, 0, -1.9488, 0, 2.2935, 0.7854])


def synth(n_boxes=3, grey=False, seed=0):
    """Synthetic front view: table plane z=0 plus box-shaped objects, rendered by ray casting the camera model."""
    rng = np.random.default_rng(seed)
    K = pg.K_DEFAULT
    R, t = E_FRONT[:, :3], E_FRONT[:, 3]
    C = -R.T @ t
    u, v = np.meshgrid(np.arange(256), np.arange(256))
    d = np.stack([(u - 128) / 128.0, (v - 128) / 128.0, np.ones_like(u, dtype=float)], -1) @ R
    s = -C[2] / d[..., 2]
    P = C + s[..., None] * d
    depth = np.where(s > 0, s, 0.0)
    rgb = np.zeros((256, 256, 3), np.uint8)
    rgb[:] = (150, 150, 150) if grey else (180, 110, 60)
    boxes = []
    for k in range(n_boxes):
        cx, cy, hs = -0.1 + 0.08 * k, rng.uniform(-0.1, 0.1), 0.02
        boxes.append((cx, cy))
        lo, hi = np.array([cx - hs, cy - hs, 0.0]), np.array([cx + hs, cy + hs, 2 * hs])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - C) / d, (hi - C) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tf = np.nanmin(np.maximum(t1, t2), axis=-1)
        m = (tn <= tf) & (tn > 0) & (tn < depth)
        depth = np.where(m, tn, depth)
        rgb[m] = (140, 140, 140) if grey else (200, 30, 30)
    depth_mm = (depth * 1000).astype(np.int16)[..., None]
    return pg.Frame(rgb=rgb, depth=depth_mm, extrinsic=E_FRONT, q=Q_HOME, eef=np.array([0, 0, 0.2, 0, 0, 0])), boxes


def test_geo_odd_inputs():
    for fr in [pg.Frame(None, None, None), pg.Frame(np.zeros((4, 4, 3)), np.zeros((4, 4)), E_FRONT),
               pg.Frame(None, np.zeros((256, 256), np.int16), E_FRONT),
               pg.Frame(np.zeros((10, 10, 3), np.uint8), np.full((256, 256), 500, np.int16), E_FRONT, q=[1, 2]),
               pg.Frame(None, np.full((256, 256), -1, np.int16), np.zeros((3, 4))),
               pg.Frame(None, np.full((256, 256, 1), 700, np.int16), E_FRONT, q=np.full(7, np.nan))]:
        s = pg.detect(fr)
        assert isinstance(s, pg.Scene)
    assert pg.detect(None).objects == []
    s = pg.detect_views([None, None])
    assert isinstance(s, pg.Scene)
    scenes, tr = pg.detect_video([])
    assert scenes == [] and tr.health()["frames"] == 0
    assert pg.colour_stats(np.zeros((0, 3)))["name"] == "unknown"
    assert pg.robot_mask(np.zeros((2, 2, 3)), [0] * 7).shape == (2, 2)


def test_geo_synthetic_counts():
    for grey in (False, True):
        fr, boxes = synth(3, grey=grey)
        s = pg.detect(fr)
        assert len(s.objects) == 3, (grey, s.summary())
        if grey:
            assert all(o.colour["achromatic"] for o in s.objects)


def test_evidence_odd_inputs():
    assert ec.count_plausible("x")[0] is False
    assert ec.count_plausible(3, lo=1, hi=5)[0] is True
    assert ec.count_plausible(6, hi=5)[0] is False
    assert ec.colours_found(None, ["red"])[0] is False
    assert ec.colours_found([{"colour": {"name": "red"}}], ["red"])[0] is True
    assert ec.colours_found([{"colour": "grey"}], ["gray"])[0] is True
    assert ec.sizes_consistent([])[0] is True
    assert ec.sizes_consistent([1, 1, 3])[0] is False
    assert ec.sizes_consistent(["a"])[0] is False
    assert ec.stable_counts([3, 3])[0] is False
    assert ec.stable_counts([3, 3, 3])[0] is True
    assert ec.stable_positions({"a": [[0, 0], [0.1, 0]]})[0] is False
    assert ec.tracker_health(None)[0] is False
    assert ec.tracker_health({"started": True, "n_merges": 0, "tracks": {"a": {"miss": 3}}})[0] is True
    assert ec.tracker_health({"started": True, "merges": [(1, [1, 2])]})[0] is False
    assert ec.unambiguous([])[0] is False
    assert ec.unambiguous({"a": 1.0, "b": 0.95})[0] is False
    assert ec.scene_ok(None)[0] is False
    ok, why = ec.all_ok((True, []), "bad")
    assert ok is False and why
    e = ec.Evidence(3, (True, []), (False, ["x"]))
    assert e.uncertain and e.reasons == ["x"]


def test_answer_sheet_offline():
    os.environ.pop("COMPASS_LLM_BROKER", None)
    sh = asr.AnswerSheet(broker="", max_calls=1)
    img = np.zeros((256, 256, 3), np.uint8)
    a = sh.ask("which?", [{"id": 1, "bbox": [10, 10, 20, 20]}], img, keys=[("k", img)])
    assert a.ok is False and "broker" in a.reason
    a = sh.ask("which?", None, None)
    assert a.ok is False
    a = sh.ask("which?", [{"id": 1}], img)            # malformed candidate: no bbox
    assert a.ok is False
    text, ims = sh.build("q", [{"id": 2, "bbox": [0, 0, 255, 255]}], img, keys=[("k", img)], hint="2")
    assert len(ims) == 4 and "Hint" in text
    assert sh._validate({"ids": [1, 1], "confidence": "high", "reason": ""}, {1}, 1).ids == [1]
    assert sh._validate({"ids": [5]}, {1}, 1).ok is False
    assert sh._validate("x", {1}, 1).ok is False
    sh2 = asr.AnswerSheet(broker="http://127.0.0.1:9", max_calls=1, timeout=2, retries=0)
    a = sh2.ask("q", [{"id": 1, "bbox": [1, 1, 5, 5]}], img)
    assert a.ok is False and sh2.calls == 1
    a = sh2.ask("q2", [{"id": 1, "bbox": [1, 1, 5, 5]}], img)
    assert a.ok is False and "budget" in a.reason
    assert asr.gripper_events([0.04] * 5 + [0.01] * 5 + [0.04] * 5) == [(5, "grasp"), (10, "release")]
    assert asr.gripper_events(None) == []
    assert asr.last_before_drop([3, 3, 3, 2, 2, 2, 2]) == [2]
    assert asr.last_before_drop("x") == []
    assert asr.crossings({"a": [(0, (0, 0)), (1, (0.1, 0))], "b": [(0, (0.2, 0)), (1, (0.11, 0))]}) == [(1, "a", "b")]
    assert asr.pick_key_frames(10, [3, 4, (8, "grasp"), 50]) == [(3, "event"), (8, "grasp")]
    assert asr.crop_sheet([], []) is None


def test_retry_and_ladder():
    fc = pr.FailureCounter()
    assert fc.fail("a", "top") == "retry"
    assert fc.fail("a", "side") == "reperceive"
    assert fc.next_approach("a", ["top", "side", "slow"]) == "slow"
    for _ in range(3):
        act = fc.fail("a")
    assert act == "give_up"
    fc.success("a")
    assert fc.count("a") == 0
    lad = pr.FallbackLadder()
    d = lad.decide("x", needs_memory=True, evidence=ec.Evidence(3, (False, ["merge"])),
                   ask=lambda: asr.Answer(False, reason="budget"), memory_guess=3)
    assert d.route == "memory_guess" and d.value == 3 and d.uncertain
    d = lad.decide("y", needs_memory=False, evidence=(None, False), ask=lambda: 1 / 0)
    assert d.route == "policy"
    d = lad.decide("z", needs_memory=True, evidence=(1, False), ask=lambda: asr.Answer(True, [4], "high"))
    assert d.route == "model" and d.value == [4]
    d = lad.decide("w", needs_memory=True, evidence=(2, True))
    assert d.route == "evidence" and d.value == 2
    st, k = pr.verify_target(None, 1, [], None, "the red object")
    assert st == "unknown"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
