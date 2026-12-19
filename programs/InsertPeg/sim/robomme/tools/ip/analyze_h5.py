#!/usr/bin/env python3
"""Inspect all 25 training demonstrations of InsertPeg from the H5 dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_ip/demos/record_dataset_InsertPeg.h5")


def main():
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"File: {H5_PATH} ({len(ep_names)} episodes)")
        ep0 = f[ep_names[0]]
        print("\nEpisode 0 datasets:")
        for k in sorted(ep0.keys()):
            ds = ep0[k]
            print(f"  {k:20s}: shape={str(ds.shape):18s} dtype={ds.dtype}")

        print("\n" + "=" * 100)
        print("ALL 25 EPISODES OVERVIEW")
        print("=" * 100)
        goals = {}
        for name in ep_names:
            ep = f[name]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs.get("difficulty", "?"))
            goals[goal] = goals.get(goal, 0) + 1
            is_demo = np.asarray(ep["is_demo"][:], dtype=bool)
            n_vid = int(is_demo.sum())
            n_exec = int((~is_demo).sum())
            tcp = np.asarray(ep["tcp"][:], dtype=float)
            fingers = np.asarray(ep["fingers"][:], dtype=float)
            if fingers.ndim > 1:
                f1 = fingers[:, 0]
            else:
                f1 = fingers

            # Video phase stats
            vid_tcp = tcp[is_demo]
            vid_f = f1[is_demo]
            exec_tcp = tcp[~is_demo]
            exec_f = f1[~is_demo]

            # Find grasp (first close) and release in video and exec
            def grasp_release_info(t_xyz, f_arr):
                if len(f_arr) == 0:
                    return {}
                closed = f_arr < 0.032
                if not closed.any():
                    return {"closed": False, "min_f": float(f_arr.min())}
                c_idx = np.nonzero(closed)[0]
                i0, i1 = int(c_idx[0]), int(c_idx[-1])
                return {
                    "closed": True,
                    "i0": i0,
                    "i1": i1,
                    "p_grasp": np.round(t_xyz[i0, :3], 3).tolist(),
                    "p_rel": np.round(t_xyz[i1, :3], 3).tolist(),
                    "min_f": round(float(f_arr[i0 : i1 + 1].min()), 4),
                    "max_z": round(float(t_xyz[:, 2].max()), 3),
                    "min_z": round(float(t_xyz[:, 2].min()), 3),
                }

            vi = grasp_release_info(vid_tcp, vid_f)
            ei = grasp_release_info(exec_tcp, exec_f)
            print(
                f"{name:11s} [{diff:6s}] vid={n_vid:3d} exec={n_exec:3d} | "
                f"vid_grasp={vi.get('p_grasp')} rel={vi.get('p_rel')} fmin={vi.get('min_f')} | "
                f"exec_grasp={ei.get('p_grasp')} rel={ei.get('p_rel')} fmin={ei.get('min_f')}"
            )

        print("\nUnique task goals:")
        for g, cnt in goals.items():
            print(f"  ({cnt:2d}x) {g!r}")

        # Inspect camera extrinsics & intrinsics & reset frame detection
        print("\n" + "=" * 100)
        print("RESET FRAME (first exec frame) PLUS_GEO DETECTION")
        print("=" * 100)
        for name in ep_names[:10]:
            ep = f[name]
            is_demo = np.asarray(ep["is_demo"][:], dtype=bool)
            idx0 = int(np.nonzero(~is_demo)[0][0])
            fr = plus_geo.Frame(
                rgb=np.asarray(ep["front_rgb"][idx0]),
                depth=np.asarray(ep["front_depth"][idx0]),
                extrinsic=np.asarray(ep["front_extrinsic"][idx0], dtype=float),
                K=np.asarray(ep["front_K"][:], dtype=float),
                q=np.asarray(ep["joints"][idx0], dtype=float),
                eef=np.asarray(ep["tcp"][idx0], dtype=float),
                finger=float(np.asarray(ep["fingers"][idx0]).ravel()[0]),
                cam="front",
                step=0,
            )
            sc = plus_geo.detect(fr)
            print(f"\n{name} (exec_idx={idx0}, plane={np.round(sc.plane, 4).tolist()}, warns={sc.warnings}):")
            for o in sc.objects:
                print(
                    f"  obj {o.id}: xy={[round(o.xy[0],3), round(o.xy[1],3)]} top={o.top:.3f} "
                    f"L={o.length:.3f} W={o.width:.3f} yaw={np.degrees(o.yaw):6.1f}deg "
                    f"area={o.area*1e4:5.1f}cm2 shape={o.shape:9s} kind={o.kind:6s} "
                    f"col={o.colour['name']:7s} rgb={o.colour['rgb']} split={o.split!r}"
                )
            if sc.dropped:
                print(f"  dropped ({len(sc.dropped)}):")
                for o in sc.dropped:
                    print(
                        f"    DROP: xy={[round(o.xy[0],3), round(o.xy[1],3)]} top={o.top:.3f} "
                        f"L={o.length:.3f} W={o.width:.3f} area={o.area*1e4:5.1f}cm2 kind={o.kind} col={o.colour['name']}"
                    )


if __name__ == "__main__":
    main()
