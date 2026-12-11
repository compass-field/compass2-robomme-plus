#!/usr/bin/env python3
"""Appearance & depth stress check on the 3 released Plus demo frames (zero starts, offline)."""
import sys
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg, registry
from tasks.binfill_plus import CubeTracker, classify_held_wrist, detect_fixtures

H5 = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_BinFill.h5")

TRANSFORMS = {
    "orig": lambda rgb, dep: (rgb, dep),
    "dim_0.35": lambda rgb, dep: (np.clip(rgb.astype(np.float32) * 0.35, 0, 255).astype(np.uint8), dep),
    "bright_1.4": lambda rgb, dep: (np.clip(rgb.astype(np.float32) * 1.4, 0, 255).astype(np.uint8), dep),
    "tint_warm": lambda rgb, dep: (np.clip(rgb.astype(np.float32) * np.array([1.22, 0.92, 0.58]), 0, 255).astype(np.uint8), dep),
    "tint_blue": lambda rgb, dep: (np.clip(rgb.astype(np.float32) * np.array([0.65, 0.90, 1.32]), 0, 255).astype(np.uint8), dep),
    "low_contrast": lambda rgb, dep: (np.clip(128.0 + (rgb.astype(np.float32) - 128.0) * 0.55, 0, 255).astype(np.uint8), dep),
    "depth_noise_3mm": lambda rgb, dep: (rgb, np.clip(dep.astype(np.int32) + np.random.default_rng(0).integers(-3, 4, size=dep.shape), 0, 10000).astype(dep.dtype)),
}

with h5py.File(H5, "r") as f:
    for tname, fn in TRANSFORMS.items():
        fx_ok, fx_unc, cube_n, wrist_ok, wrist_tot = 0, 0, [], 0, 0
        for ep_name in sorted(f.keys()):
            g = f[ep_name]
            fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
            rgb0, dep0 = fn(fr0.rgb, fr0.depth)
            fr_t = pg.Frame(rgb=rgb0, depth=dep0, extrinsic=fr0.extrinsic, K=fr0.K, q=fr0.q, eef=fr0.eef, finger=fr0.finger, cam="front", step=0)
            fx = detect_fixtures(fr_t, sheet=None)
            fx_base = detect_fixtures(fr0, sheet=None)
            err = max(np.linalg.norm(fx["bin_xy"] - fx_base["bin_xy"]), np.linalg.norm(fx["button_xy"] - fx_base["button_xy"]))
            if err < 0.03:
                fx_ok += 1
            if fx["uncertain"]:
                fx_unc += 1
            # Test cube detection at mid-episode t=220
            fr_m = pg.frame_from_h5(g["timestep_220"], "front", 220)
            rgb_m, dep_m = fn(fr_m.rgb, fr_m.depth)
            obs_m = SimpleNamespace(step=220, rgb=rgb_m, depth=dep_m, extrinsic=fr_m.extrinsic, q=fr_m.q, p=fr_m.eef[:3], finger=fr_m.finger)
            tr = CubeTracker(fx["belt"], fx["bin_xy"], fx["button_xy"])
            dets = tr.detect_cubes(obs_m)
            cube_n.append(len(dets))
        print(f"  {tname:16s}: fixtures_match={fx_ok}/3 uncertain={fx_unc}/3 mid_cubes={cube_n}")
