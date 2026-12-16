#!/usr/bin/env python3
"""Gate B VLM-on vs VLM-off ablation on genuinely ambiguous StopCube episodes (non-canonical phrasing & multi-cube clutter)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tasks import registry, plus_geo as pg  # noqa: F401
from tasks.stopcube_plus import classify_scene_geo, compile_stopcube_vlm, parse_stop_instruction, unproject_depth

H5_PATH = Path("<DEV_ROOT>/sc/demos/h5/record_dataset_StopCube.h5")
SKILL_DIR = HERE.parents[3] / "skills" / "sim" / "robomme" / "stopcube"


def add_synthetic_cube(rgb: np.ndarray, depth: np.ndarray, ext: np.ndarray,
                       world_xy: tuple[float, float], color_rgb: tuple[int, int, int],
                       size_m: float = 0.04, top_z: float = 0.032):
    """Ray-cast a synthetic distractor cube into front RGB and depth."""
    r = rgb.copy()
    d = depth.astype(np.float32).copy()
    K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
    R, t = ext[:, :3], ext[:, 3]
    xs = np.linspace(world_xy[0] - size_m / 2, world_xy[0] + size_m / 2, 24)
    ys = np.linspace(world_xy[1] - size_m / 2, world_xy[1] + size_m / 2, 24)
    zs = np.linspace(0.002, top_z, 16)
    # Paint top face + front-facing walls
    pts = []
    for x in xs:
        for y in ys:
            pts.append([x, y, top_z])
    for z in zs:
        for y in ys:
            pts.append([world_xy[0] + size_m / 2, y, z])
        for x in xs:
            pts.append([x, world_xy[1] - size_m / 2, z])
            pts.append([x, world_xy[1] + size_m / 2, z])
    Pw = np.array(pts, dtype=float)
    Pc = (R @ Pw.T).T + t[None, :]
    valid = Pc[:, 2] > 0.05
    Pc = Pc[valid]
    u = np.round(K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2]).astype(int)
    inb = (u >= 0) & (u < 256) & (v >= 0) & (v < 256)
    u, v, z_mm = u[inb], v[inb], Pc[inb, 2] * 1000.0
    for ui, vi, zm in zip(u, v, z_mm):
        cur_d = d[vi, ui, 0] if d.ndim == 3 else d[vi, ui]
        if cur_d <= 0 or zm < cur_d:
            if d.ndim == 3:
                d[vi, ui, 0] = zm
            else:
                d[vi, ui] = zm
            r[vi, ui] = color_rgb
    return r, d.astype(depth.dtype)


def main():
    out_dir = Path("<DEV_ROOT>/sc/work/ana/vlm_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        # (name, epk, instruction, expected_n, add_distractor_cfg, expect_distractor_selected_by_vlm)
        (
            "phrase_skip_3",
            "episode_0",
            "do not press on the first three passes; stop the cube on the pass immediately following those",
            4, None, False,
        ),
        (
            "phrase_twice_then_next",
            "episode_1",
            "let the cube reach the target twice without stopping, then halt it on the subsequent arrival",
            3, None, False,
        ),
        (
            "phrase_ring_recolor_offset",
            "episode_2",
            "allow eight arrivals at the blue circular marker and stop the cube on the very next pass",
            9, None, False,
        ),
        (
            "multi_cube_pick_green",
            "episode_0",
            "press the button to stop the green cube on the target for the fourth time",
            4, {"xy": (0.12, 0.08), "rgb": (40, 200, 60)}, True,
        ),
        (
            "multi_cube_pick_purple_ignore_red",
            "episode_2",
            "press the button to stop the purple cube on the blue ring on its seventh visit",
            7, {"xy": (-0.06, 0.14), "rgb": (220, 45, 45)}, False,
        ),
    ]

    vlm_on_pass = 0
    vlm_off_pass = 0
    rows = []

    with h5py.File(H5_PATH, "r") as f:
        for name, epk, goal, exp_n, dist_cfg, pick_new_cube in cases:
            g = f[epk]
            obs0 = g["timestep_0/obs"]
            rgb = np.asarray(obs0["front_rgb"][()], dtype=np.uint8)
            depth = np.asarray(obs0["front_depth"][()], dtype=float).squeeze()
            ext = np.asarray(obs0["front_camera_extrinsic"][()], dtype=float)
            q = np.asarray(obs0["joint_state"][()], dtype=float)
            eef = np.asarray(obs0["eef_state"][()], dtype=float)
            if dist_cfg is not None:
                rgb, depth = add_synthetic_cube(rgb, depth, ext, dist_cfg["xy"], dist_cfg["rgb"])

            fr = pg.Frame(rgb=rgb, depth=depth, extrinsic=ext, K=None, q=q, eef=eef, finger=0.04, cam="front", step=0)
            sc = pg.detect(fr)
            table_z = float(sc.plane[2])
            Pw, _, _ = unproject_depth(depth, ext, z_range=(table_z + 0.004, table_z + 0.12))
            inst = parse_stop_instruction(goal)
            geo = classify_scene_geo(sc, Pw, inst)

            # Determine expected cube_id (either the synthetic cube if pick_new_cube else the original cube)
            expected_cube_xy = np.array(dist_cfg["xy"]) if (dist_cfg and pick_new_cube) else None
            if expected_cube_xy is not None:
                exp_cube = min(sc.objects, key=lambda o: np.linalg.norm(np.asarray(o.xy) - expected_cube_xy))
            else:
                # Original cube is the non-button, non-target object closest to original ep's cube0
                orig_fr = pg.frame_from_h5(g["timestep_0"], "front", 0)
                orig_sc = pg.detect(orig_fr)
                orig_Pw, _, _ = unproject_depth(orig_fr.depth, orig_fr.extrinsic, z_range=(table_z + 0.004, table_z + 0.12))
                orig_geo = classify_scene_geo(orig_sc, orig_Pw, {"cube_color": None, "target_color": None, "button_color": None})
                exp_cube = min(sc.objects, key=lambda o: np.linalg.norm(np.asarray(o.xy) - np.asarray(orig_geo["cube"].xy)))

            # VLM-OFF verdict
            off_n = inst["visit_count"]
            off_cube_id = geo["cube"].id if geo["cube"] else None
            off_ok = (off_n == exp_n) and (off_cube_id == exp_cube.id)
            if off_ok:
                vlm_off_pass += 1

            # VLM-ON verdict (real gpt-6.1-sol effort="high")
            calls = []
            ans = compile_stopcube_vlm(
                rgb, sc.objects, goal, SKILL_DIR, out_dir / name, calls,
                log=lambda m: print(f"  [{name}] {m}"), effort="high", timeout=110, max_calls=2,
            )
            on_n = ans.get("visit_count") if isinstance(ans, dict) and ans.get("confident") else off_n
            on_cube_id = ans.get("cube_id") if isinstance(ans, dict) and ans.get("confident") else off_cube_id
            on_ok = (on_n == exp_n) and (on_cube_id == exp_cube.id)
            if on_ok:
                vlm_on_pass += 1

            rows.append({
                "case": name, "expected_n": exp_n, "expected_cube_id": exp_cube.id,
                "vlm_off": {"n": off_n, "cube_id": off_cube_id, "ok": off_ok},
                "vlm_on": {"n": on_n, "cube_id": on_cube_id, "ok": on_ok, "wall_s": calls[0]["wall_s"] if calls else None},
            })
            print(f"CASE {name:34s}: VLM-OFF={'PASS' if off_ok else 'FAIL'} (N={off_n}, cube={off_cube_id}) | "
                  f"VLM-ON={'PASS' if on_ok else 'FAIL'} (N={on_n}, cube={on_cube_id})")

    summary = {"vlm_off": f"{vlm_off_pass}/{len(cases)}", "vlm_on": f"{vlm_on_pass}/{len(cases)}", "rows": rows}
    (out_dir / "ablation.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAblation summary: VLM-OFF {vlm_off_pass}/{len(cases)} vs VLM-ON {vlm_on_pass}/{len(cases)}")


if __name__ == "__main__":
    main()
