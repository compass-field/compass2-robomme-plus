"""Unit tests for PickHighlight perception, tracker, highlight detector, and field invariants."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry  # noqa: F401
from tasks import pickhighlight_plus as ph


def test_registered():
    assert "PickHighlight" in registry.TASKS
    spec = registry.TASKS["PickHighlight"]
    assert spec.robot == "gripper"
    assert spec.skill == "pickhighlight"
    assert spec.injector == "tools.pickhighlight.inject:make"
    print("ok test_registered")


def test_plane_heights():
    w = np.zeros((4, 4, 3), dtype=float)
    w[:, :, 2] = 0.04
    h = ph._plane_heights(w, (0.0, 0.0, 0.01))
    assert np.allclose(h, 0.03)
    h2 = ph._plane_heights(w, None)
    assert np.allclose(h2, 0.04)
    print("ok test_plane_heights")


def test_fresh_bumps_not_shared():
    # Ensure Stage.__post_init__ mutates fresh Bump instances, never shared ones
    from field import Bump, Stage, Workspace
    b1 = [Bump("c1", np.array([0.0, 0.0, 0.02]), np.array([0.03, 0.03, 0.05]))]
    b2 = [Bump("c1", np.array([0.0, 0.0, 0.02]), np.array([0.03, 0.03, 0.05]))]
    s1 = Stage("s1", np.array([0.05, 0.0, 0.02]), [0.02]*3, Workspace([0.05, 0.0, 0.02], 0.04, 0.15), b1)
    s2 = Stage("s2", np.array([0.20, 0.0, 0.02]), [0.02]*3, Workspace([0.20, 0.0, 0.02], 0.04, 0.15), b2)
    assert s1.bumps[0] is not s2.bumps[0]
    assert s1.bumps[0].kappa < s2.bumps[0].kappa
    print("ok test_fresh_bumps_not_shared")


if __name__ == "__main__":
    test_registered()
    test_plane_heights()
    test_fresh_bumps_not_shared()


def test_v9_fusion_white_table_and_glare():
    from tasks import registry
    from tasks.pickhighlight_plus import PickHighlightVLM, CubeTrack
    from tasks import evidence_check as ec

    class _DummyAns:
        def __init__(self, ids, conf="high"):
            self.ok = True
            self.ids = ids
            self.confidence = conf
            self.latency = 1.0
            self.reason = "test"

    class _DummySheet:
        def __init__(self, ids, conf="high"):
            self._ans = _DummyAns(ids, conf)
        def ask(self, **kw):
            return self._ans

    class _DummyTracker:
        def __init__(self, tracks):
            self.tracks = tracks
            self.ext0 = np.eye(4)
            self.rgb0 = np.zeros((256, 256, 3), dtype=np.uint8)
            self.rgb0_f = self.rgb0.astype(np.float32)
            self.hl_bursts = [{"peak_t": 20, "peak_rgb": self.rgb0}]
            self.frame_buf = []

    # Case 1: White table where depth saw [1, 2, 5] cleanly (ev.ok, margin=0.72), VLM hallucinated 3 instead of 5
    tracks = {
        1: CubeTrack(1, np.array([0.0, 0.0]), np.zeros(2), np.zeros(3), 0.04, (0,0,0,0), (10,10), "red", hl_max_rgb=0.1, hl_max_dep=0.85, hl_max_comb=0.85, hl_active_frames=10),
        2: CubeTrack(2, np.array([0.1, 0.0]), np.zeros(2), np.zeros(3), 0.04, (0,0,0,0), (20,20), "red", hl_max_rgb=0.1, hl_max_dep=0.82, hl_max_comb=0.82, hl_active_frames=10),
        3: CubeTrack(3, np.array([0.2, 0.0]), np.zeros(2), np.zeros(3), 0.04, (0,0,0,0), (30,30), "red", hl_max_rgb=0.0, hl_max_dep=0.0, hl_max_comb=0.0, hl_active_frames=0),
        5: CubeTrack(5, np.array([0.0, 0.1]), np.zeros(2), np.zeros(3), 0.04, (0,0,0,0), (40,40), "red", hl_max_rgb=0.1, hl_max_dep=0.80, hl_max_comb=0.80, hl_active_frames=10),
    }
    tr = _DummyTracker(tracks)
    vlm = PickHighlightVLM.__new__(PickHighlightVLM); vlm.sheet = _DummySheet([1, 2, 3], "high"); vlm.log = None; vlm.events = []
    ev = ec.Evidence([1, 2, 5], (True, ""))
    out, _ = vlm.verify_highlights(tr, [1, 2, 5], ev, margin=0.72)
    assert out == [1, 2, 5], f"Expected [1, 2, 5] on white table, got {out}"

    # Case 2: Static-at-t0 / uncertain evidence (ev.ok=False) -> VLM rescues missed cube 3
    ev_unc = ec.Evidence([], (False, "no_burst"))
    tr.hl_bursts = []
    out2, _ = vlm.verify_highlights(tr, [], ev_unc, margin=0.0)
    assert out2 == [1, 2, 3], f"Expected VLM rescue [1, 2, 3] when ev uncertain, got {out2}"

    # Case 3: RGB-only glare on cube 4 (hl_max_dep=0.05) -> VLM drops glare
    tracks[4] = CubeTrack(4, np.array([0.1, 0.1]), np.zeros(2), np.zeros(3), 0.04, (0,0,0,0), (50,50), "red", hl_max_rgb=0.65, hl_max_dep=0.05, hl_max_comb=0.65, hl_active_frames=8)
    tr.hl_bursts = [{"peak_t": 20, "peak_rgb": tr.rgb0}]
    vlm3 = PickHighlightVLM.__new__(PickHighlightVLM); vlm3.sheet = _DummySheet([1, 2, 5], "high"); vlm3.log = None; vlm3.events = []
    out3, _ = vlm3.verify_highlights(tr, [1, 2, 4, 5], ev, margin=0.72)
    assert out3 == [1, 2, 5], f"Expected glare cube 4 dropped, got {out3}"
