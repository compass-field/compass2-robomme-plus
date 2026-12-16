#!/usr/bin/env python3
"""Offline adversarial stress test on Plus demos: unseen target colors, complex phrasing, sparse sampling (200 frames),
and wider/dual occluder masks + VLM validation."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import vus_perception as vp
from tools.vus.test_plus_demos import build_video_data_from_h5

H5_PATH = Path("<DEV_ROOT>/vus/demos/h5/record_dataset_VideoUnmaskSwap.h5")
CACHE_DIR = Path("<DEV_ROOT>/vus/work/ana/stress_vlm_cache")


def test_unseen_instructions_and_colors(f):
    print("=== Stress 1: Unseen Target Colors & Complex Phrasing (VLM effort=high) ===")
    cases = [
        ("episode_1", "Watch the video carefully, then pick up all containers hiding orange cubes, followed by the one hiding the purple cube, and finally the white cube.",
         [("orange", True, 2), ("purple", False, 1), ("white", False, 1)]),
        ("episode_2", "Watch the video carefully, then pick up the container hiding the black cube, followed by all containers hiding yellow cubes, and finally the one hiding the red cube.",
         [("black", False, 1), ("yellow", True, 2), ("red", False, 1)]),
        ("episode_0", "Watch the video carefully, then pick up the container hiding the yellow cube, followed by the orange cube, and finally all green cubes.",
         [("yellow", False, 1), ("orange", False, 1), ("green", True, 3)]),
    ]
    ok_all = True
    for ek, goal, expected in cases:
        vd, _, _ = build_video_data_from_h5(f[ek], sample_512=True, perturb="clean")
        uinfo = vp.find_unmask_and_cover(vd, log=lambda m: None)
        calls = []
        out = vp.verify_unmask_binding_vlm(goal, vd, uinfo, calls_list=calls, max_calls=2, cache_dir=CACHE_DIR / ek, log=lambda m: None)
        got = [(vp.canon_color(g["color"]), bool(g["pick_all"]), len(g["cube_ids"])) for g in (out or {}).get("pick_groups", [])]
        ok = (got == expected)
        if not ok:
            ok_all = False
        ws = calls[0]["wall_s"] if calls else 0.0
        print(f"  {ek}: ok={ok} wall={ws}s got={got} want={expected}")
    return ok_all


def test_harsh_occlusion_and_2x_speed(f):
    print("\n=== Stress 2: 2x Faster Sampling (256 & 200 frames) + Blinded Front View (Wrist-Only Motion!) ===")
    # Simulate a HUGE front occluder by zeroing out half of front depth during motion, AND 2x speed (256 frames)
    ok_cnt, tot = 0, 0
    for ek in sorted(f.keys()):
        g = f[ek]
        for n_samp, blind_front in [(256, False), (200, False), (512, True)]:
            tot += 1
            vd, n_vid, n = build_video_data_from_h5(g, sample_512=False, perturb="clean")
            # Subsample to n_samp
            idx = np.linspace(0, n_vid - 1, n_samp).round().astype(int).tolist() + [n_vid]
            sub = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == n_vid + 1 else v) for k, v in vd.items()}
            uinfo = vp.find_unmask_and_cover(sub, log=lambda m: None)
            if blind_front:
                # Mask out center-right 60% of front depth AFTER unmask to simulate a massive wide occluder!
                sub["front_depth"][uinfo["cover_i"]:, :, 90:240] = 0
            tr = vp.ContainerTracker(uinfo, K_f=sub["front_K"], K_w=sub["wrist_K"])
            tr.track_video(sub, cover_i=uinfo["cover_i"])
            # Live settle frames
            for t in range(n_vid + 1, min(n_vid + 75, n)):
                o = g[f"timestep_{t}/obs"]
                fd = o["front_depth"][()].squeeze().copy()
                if blind_front:
                    fd[:, 90:240] = 0
                tr.step_frame(t, fd, o["front_camera_extrinsic"][()], o["wrist_depth"][()].squeeze(), o["wrist_camera_extrinsic"][()], eef_p=o["eef_state"][()])
            # Compare against expert picks
            from tools.vus.test_plus_demos import extract_expert_picks
            exps = extract_expert_picks(g, n_vid, n)
            m = 0
            for want_col, pxy in exps:
                bk = min(tr.tracks.keys(), key=lambda k: float(np.linalg.norm(tr.tracks[k].xy - pxy)))
                dist = float(np.linalg.norm(tr.tracks[bk].xy - pxy))
                if tr.tracks[bk].color == want_col and dist < 0.028:
                    m += 1
            ok = (m == len(exps))
            if ok:
                ok_cnt += 1
            th = tr.health()
            print(f"  {ek} samp={n_samp:3d} wide_occ={str(blind_front):5s}: {m}/{len(exps)} ok={ok} max_unseen={max(th['unseen'].values())} merges={th['merges']}")
    print(f"Stress 2 total: {ok_cnt}/{tot}")
    return ok_cnt == tot


def main():
    with h5py.File(H5_PATH, "r") as f:
        s1 = test_unseen_instructions_and_colors(f)
        s2 = test_harsh_occlusion_and_2x_speed(f)
    print(f"\nOVERALL STRESS: s1={s1}, s2={s2}")


if __name__ == "__main__":
    main()
