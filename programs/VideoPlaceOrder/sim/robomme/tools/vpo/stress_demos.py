#!/usr/bin/env python3
"""Offline stress test of VideoPlaceOrder perception & tracking on the 3 Plus demos under appearance, noise & sampling stress."""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry  # noqa: F401
from tasks import vpo_plus as vpo

RNG = np.random.default_rng(42)


@dataclass
class DummyCtx:
    dump: Path
    out: Path
    instruction: str
    reset: dict
    calls: list = field(default_factory=list)
    opts: dict = field(default_factory=dict)

    def log(self, msg):
        pass


def transform_rgbs(rgbs: np.ndarray, mode: str) -> np.ndarray:
    x = rgbs.astype(np.float32)
    if mode == "clean":
        return rgbs
    if mode == "dim":
        return np.clip(x * 0.35, 0, 255).astype(np.uint8)
    if mode == "bright":
        return np.clip(x * 1.65, 0, 255).astype(np.uint8)
    if mode == "tint_warm":
        return np.clip(x * np.array([1.35, 1.05, 0.55], dtype=np.float32), 0, 255).astype(np.uint8)
    if mode == "tint_blue":
        return np.clip(x * np.array([0.55, 0.95, 1.35], dtype=np.float32), 0, 255).astype(np.uint8)
    if mode == "spot":
        H, W = rgbs.shape[1:3]
        v, u = np.mgrid[0:H, 0:W]
        gain = (0.30 + 1.5 * np.exp(-((u - 80) ** 2 + (v - 100) ** 2) / (2 * 50.0 ** 2))
                + 1.3 * np.exp(-((u - 190) ** 2 + (v - 160) ** 2) / (2 * 55.0 ** 2))).astype(np.float32)
        return np.clip(x * gain[None, ..., None], 0, 255).astype(np.uint8)
    return rgbs


def main():
    h5p = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoPlaceOrder.h5")
    modes = [
        ("clean_512", "clean", 512, 0.0),
        ("down_350", "clean", 350, 0.0),
        ("dim", "dim", 512, 0.0),
        ("bright", "bright", 512, 0.0),
        ("tint_warm", "tint_warm", 512, 0.0),
        ("tint_blue", "tint_blue", 512, 0.0),
        ("spot", "spot", 512, 0.0),
        ("depth_noise_2mm", "clean", 512, 2.0),
    ]
    with h5py.File(h5p, "r") as f:
        for mode_name, rgb_mode, max_f, d_sigma in modes:
            passed = 0
            excs = 0
            details = []
            for epk in sorted(f.keys()):
                g = f[epk]
                ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
                n = len(ts)
                nv = int(sum(bool(g[t]["info/is_video_demo"][()]) for t in ts))
                goal = g["setup/task_goal"][()][0].decode()
                K = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
                E = np.asarray(g[ts[nv]]["obs/front_camera_extrinsic"][()], dtype=float)

                v_idx = np.linspace(0, nv - 1, min(nv, max_f)).round().astype(int).tolist()
                all_idx = v_idx + [nv]
                rgbs = transform_rgbs(np.stack([g[ts[i]]["obs/front_rgb"][()] for i in all_idx]), rgb_mode)
                depths = np.stack([g[ts[i]]["obs/front_depth"][()].squeeze().astype(np.int16) for i in all_idx])
                if d_sigma > 0:
                    noise = RNG.normal(0.0, d_sigma, size=depths.shape).round().astype(np.int16)
                    depths = np.where(depths > 0, np.clip(depths.astype(np.int32) + noise, 1, 30000).astype(np.int16), 0)
                eefs = np.stack([g[ts[i]]["obs/eef_state"][()].astype(float)[:6] for i in all_idx])
                grips = np.stack([g[ts[i]]["obs/gripper_state"][()].astype(float)[:2] for i in all_idx])
                joints = np.stack([g[ts[i]]["obs/joint_state"][()].astype(float)[:7] for i in all_idx])
                src_idx = np.array(v_idx + [0], dtype=int)

                # Expert grasp & release from observations
                ex_eefs = np.array([g[ts[i]]["obs/eef_state"][()][:3] for i in range(nv, n)])
                ex_w = np.array([g[ts[i]]["obs/gripper_state"][()].mean() for i in range(nv, n)])
                st, ex_g, ex_r = "open", None, None
                for k in range(len(ex_w)):
                    if st == "open" and ex_w[k] < 0.028:
                        st = "closed"
                        if ex_g is None:
                            ex_g = ex_eefs[k, :2]
                    elif st == "closed" and ex_w[k] > 0.033:
                        ex_r = ex_eefs[k, :2]
                        break
                try:
                    with tempfile.TemporaryDirectory() as td:
                        tdp = Path(td)
                        np.savez_compressed(tdp / "demo.npz", rgb=rgbs, depth=depths, eef=eefs,
                                            gripper=grips, joints=joints, src_index=src_idx)
                        ctx = DummyCtx(dump=tdp, out=tdp, instruction=goal, reset={"extrinsic": E, "intrinsics": K})
                        ev = vpo.analyze_video_evidence(ctx, sheet=None, variant="no_model")
                        dc = float(np.linalg.norm(ev["cube_xy"] - ex_g))
                        dt = float(np.linalg.norm(ev["target_xy"] - ex_r))
                        ok = (dc < 0.03 and dt < 0.03)
                        passed += int(ok)
                        details.append(f"{epk[-1]}:{'OK' if ok else 'FAIL'}({ev['cube_dec'].route[0]}/{ev['target_dec'].route[0]})")
                except Exception as exc:
                    excs += 1
                    details.append(f"{epk[-1]}:EXC({exc!r})")
            print(f"{mode_name:16s} : {passed}/3 pass, {excs} exc | {' '.join(details)}")


if __name__ == "__main__":
    main()
