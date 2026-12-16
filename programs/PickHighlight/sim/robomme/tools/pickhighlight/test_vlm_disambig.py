#!/usr/bin/env python3
"""Offline VLM validation of Call Site 2 (disambiguate_target) on hard Plus demo rearrangement waves."""
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry  # noqa: F401
from tasks import pickhighlight_plus as ph
from tools.pickhighlight.test_plus_demos import H5_PATH, load_reset_dict

OUT = Path("<DEV_ROOT>/ph/work/ana/vlm_disambig_val")
OUT.mkdir(parents=True, exist_ok=True)

with h5py.File(H5_PATH, "r") as f:
    g = f["episode_2"]
    reset = load_reset_dict(g)
    btn_xy, btn_top, plane, init_cubes, _ = ph.detect_button_and_init(reset)
    tracker = ph.CubeTrackerAndHL(reset, btn_xy, btn_top, plane, init_cubes)
    vlm = ph.PickHighlightVLM(OUT, log=print, max_calls=4, effort="high", timeout=110)

    # Replay t=1..82 (covers Wave 1 t=35..78 where highlighted cube 15 moves significantly!)
    for t in range(1, 83):
        obs = g[f"timestep_{t}/obs"]
        rgb = np.asarray(obs["front_rgb"][()], dtype=np.uint8)
        depth = np.asarray(obs["front_depth"][()], dtype=float).squeeze()
        ext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
        q = np.asarray(obs["joint_state"][()], dtype=float)
        eef = np.asarray(obs["eef_state"][()], dtype=float)
        finger = float(np.asarray(obs["gripper_state"][()]).ravel()[0])
        tracker.update_from_obs(t, rgb, depth, ext, q, eef, finger, watch_hl=(t <= 40))

    # Pick the highlighted cube that moved the most in Wave 1!
    hl_ids = [7, 8, 11, 12, 15, 17]
    for tid in hl_ids:
        tracker.tracks[tid].highlighted = True
    moved_most = max(hl_ids, key=lambda tid: float(np.linalg.norm(tracker.tracks[tid].xy - tracker.tracks[tid].history[0][1])))
    tr = tracker.tracks[moved_most]
    disp = float(np.linalg.norm(tr.xy - tr.history[0][1]))
    print(f"Wave 1 most-moved highlighted cube: tid={moved_most}, disp={disp:.3f}m ({tr.history[0][1].round(3).tolist()} -> {tr.xy.round(3).tolist()})")

    # Test Call Site 2 (clean dense 6-frame window across t=34..82)
    tr.ambiguity_window_start = 34
    res_tid, rec = vlm.disambiguate_target(tracker, moved_most, tracker.ext0, "offline_val_wave1_clean")
    print(f"Disambig clean: expected={moved_most}, vlm={rec['vlm_ids']}, match={rec['vlm_ids']==[moved_most]}, latency={rec['latency']}s, conf={rec['confidence']}")

    # Now test with a synthetic occluder bar painted across mid-wave frames t=48..62!
    orig_buf = list(tracker.frame_buf)
    occ_buf = []
    for s, im, pmap in orig_buf:
        im2 = im.copy()
        if 48 <= s <= 62:
            im2[50:120, 80:175] = [100, 100, 105]
        occ_buf.append((s, im2, pmap))
    tracker.frame_buf.clear()
    tracker.frame_buf.extend(occ_buf)
    tr.ambiguity_window_start = 34
    res_tid2, rec2 = vlm.disambiguate_target(tracker, moved_most, tracker.ext0, "offline_val_wave1_occluded")
    print(f"Disambig occluded: expected={moved_most}, vlm={rec2['vlm_ids']}, match={rec2['vlm_ids']==[moved_most]}, latency={rec2['latency']}s, conf={rec2['confidence']}")
