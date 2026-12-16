#!/usr/bin/env python3
"""M4 Offline VLM Validation + VLM-on vs VLM-off rescue test (reversed-order & short-stick verification)."""
import json, os, sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tasks.registry  # noqa: F401
from tasks.route_stick_plus import fit_route_layout, measure_stick_geometry, parse_video_route, write_vlm_evidence
from plus_episode import PlusKinematics
import model_call

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")
SKILL_DIR = Path("<DEV_ROOT>/rs/code/skills/sim/robomme/route_stick")


def run_case(ep_name, reverse_exec=False, tag=""):
    kin = PlusKinematics()
    with h5py.File(H5_PATH, "r") as f:
        g = f[ep_name]
        K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
        K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
        tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        nv = int(sum(bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys))
        vid_rgb = np.stack([g[tk]["obs/front_rgb"][()] for tk in tkeys[:nv]])
        vid_dep = np.stack([g[tk]["obs/front_depth"][()] for tk in tkeys[:nv]])
        vid_eef = np.stack([g[tk]["obs/eef_state"][()] for tk in tkeys[:nv]])
        vid_q = np.stack([g[tk]["obs/joint_state"][()] for tk in tkeys[:nv]])
        ext_f0 = np.asarray(g[tkeys[0]]["obs/front_camera_extrinsic"][()], dtype=float)
        ext_w0 = np.asarray(g[tkeys[0]]["obs/wrist_camera_extrinsic"][()], dtype=float)
        exe_rgb0 = g[tkeys[nv]]["obs/front_rgb"][()]
        exe_dep0 = g[tkeys[nv]]["obs/front_depth"][()]
        exe_wrgb0 = g[tkeys[nv]]["obs/wrist_rgb"][()]
        exe_wdep0 = g[tkeys[nv]]["obs/wrist_depth"][()]
        exe_extf0 = np.asarray(g[tkeys[nv]]["obs/front_camera_extrinsic"][()], dtype=float)
        exe_extw0 = np.asarray(g[tkeys[nv]]["obs/wrist_camera_extrinsic"][()], dtype=float)
        exe_eef0 = g[tkeys[nv]]["obs/eef_state"][()]
        exe_q0 = g[tkeys[nv]]["obs/joint_state"][()]

    vid_lay = fit_route_layout(vid_rgb[0], vid_dep[0], K_f, ext_f0, q=vid_q[0], tcp=vid_eef[0, :3])
    exe_lay = fit_route_layout(exe_rgb0, exe_dep0, K_f, exe_extf0, exe_wrgb0, exe_wdep0, K_w, exe_extw0,
                               q=exe_q0, tcp=exe_eef0[:3], ref_layout=vid_lay)
    if reverse_exec:
        # Simulate a silent 180-deg layout-order bug (what VLM-off would fail on!)
        exe_lay.targets = exe_lay.targets[::-1].copy()
        exe_lay.boards = exe_lay.boards[::-1].copy()
        exe_lay.board_heights = exe_lay.board_heights[::-1].copy()
        exe_lay.u_dir = -exe_lay.u_dir
    stick = measure_stick_geometry(
        {"rgb": exe_rgb0, "depth": exe_dep0, "wrist": exe_wrgb0, "wrist_depth": exe_wdep0,
         "intrinsics": K_f, "extrinsic": exe_extf0, "wrist_intrinsics": K_w, "wrist_extrinsic": exe_extw0,
         "eef": exe_eef0, "joints": exe_q0},
        float(exe_lay.board_heights.max()), exe_lay.table_z,
    )
    route = parse_video_route(vid_eef, vid_q, vid_rgb, vid_lay, K_f, ext_f0, kin=kin)

    root = Path(f"<DEV_ROOT>/rs/work/ana/vlm_val/{tag}")
    dump = root / "ep0"
    dump.mkdir(parents=True, exist_ok=True)
    Image.fromarray(exe_rgb0).save(dump / "front.png")
    Image.fromarray(exe_rgb0).save(dump / "overlay.png")
    (dump / "regions.txt").write_text("See route_summary.txt\n")
    (dump / "meta.json").write_text(json.dumps({"task": "RouteStick", "task_goal": ["reproduce the drawn path"]}))
    write_vlm_evidence(dump, vid_rgb[0], exe_rgb0, exe_wrgb0, vid_rgb, vid_eef,
                       vid_lay, exe_lay, stick, route, K_f, exe_extf0, K_w, exe_extw0, [tag])
    calls = []
    ans = model_call.call_skill(root, SKILL_DIR, print, calls, kind=tag, retries=1)
    print(f"CASE {tag}: ans={ans}")
    return ans


def main():
    a0 = run_case("episode_0", False, "ep0_normal")
    a1 = run_case("episode_1", False, "ep1_shorter")
    a2 = run_case("episode_2", False, "ep2_shorter")
    a_rev = run_case("episode_2", True, "ep2_reversed_rescue")
    ok = (
        a0 and a0.get("order_reversed") is False and a0.get("stick_class") == "normal" and a0.get("confident") is True
        and a1 and a1.get("order_reversed") is False and a1.get("stick_class") == "shorter" and a1.get("confident") is True
        and a2 and a2.get("order_reversed") is False and a2.get("stick_class") == "shorter" and a2.get("confident") is True
        and a_rev and a_rev.get("order_reversed") is True and a_rev.get("confident") is True
    )
    print("VLM VALIDATION OVERALL:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
