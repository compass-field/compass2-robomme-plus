"""Offline dry-run of the full build_plus + compile + post-lift stage planner on the 5 Plus demos.

Spends 0 Plus starts! Tests:
  1. Video analysis + Plus geo detection + evidence check
  2. Live LLM compile call via COMPASS_LLM_BROKER (http://127.0.0.1:8770)
  3. Tool/cube/target/aux binding + full post-lift stage geometry & IK reachability.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from plus_episode import PlusKinematics, write_layout_dump
from tasks import registry
from tasks import mc_plus as mp
from tasks import mc_video as mv
from tasks import plus_geo as pg
from tasks import registry

H5_PATH = "<PLUS_DEMOS_DIR>/h5/record_dataset_MoveCube.h5"
OUT_ROOT = Path("<DEV_RUNS_DIR>")


def main():
    os.environ.setdefault("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
    os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")
    os.environ.setdefault("COMPILE_MODEL", "gpt-6.1-sol")
    kin = PlusKinematics()
    spec = registry.get("MoveCube")
    skill_dir = Path("<DEV_ROOT>")

    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            ep = f[ek]
            n = len([k for k in ep.keys() if k.startswith("timestep_")])
            var = ep["setup/variant"][()].decode()
            nv = sum(bool(ep[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
            goal = ep["setup/task_goal"][()][0].decode()

            vid = []
            for t in range(nv + 1):
                g = ep[f"timestep_{t}"]
                vid.append({
                    "rgb": np.asarray(g["obs/front_rgb"][()]),
                    "wrist": np.asarray(g["obs/wrist_rgb"][()]),
                    "depth": np.asarray(g["obs/front_depth"][()]).squeeze().astype(float),
                    "wrist_depth": np.asarray(g["obs/wrist_depth"][()]).squeeze().astype(float),
                    "extrinsic": np.asarray(g["obs/front_camera_extrinsic"][()], dtype=float),
                    "wrist_extrinsic": np.asarray(g["obs/wrist_camera_extrinsic"][()], dtype=float),
                    "wrist_intrinsics": None,
                    "joints": np.asarray(g["obs/joint_state"][()], dtype=float),
                    "eef": np.asarray(g["obs/eef_state"][()], dtype=float),
                    "finger": float(np.mean(g["obs/gripper_state"][()])),
                    "src_index": t,
                })

            out = OUT_ROOT / f"{ek}_{var}"
            dump = out / "dump" / "ep0"
            out.mkdir(parents=True, exist_ok=True)
            write_layout_dump(dump, vid[:-1], vid[-1], goal, task="MoveCube")
            calls = []

            def _log(msg):
                print(f"  [{var}] {msg}")

            class DummyEp:
                def __init__(self):
                    self.obs = None
                    self.steps = 0
                    self.restore_orientation = True

            ctx = SimpleNamespace(
                task="MoveCube",
                spec=spec,
                out=out,
                dump=dump,
                instruction=goal,
                reset=vid[-1],
                episode=DummyEp(),
                step_limit=1200,
                regions=json.loads((dump / "regions.json").read_text()),
                video_len=nv,
                opts=dict(spec.opts),
                log=_log,
                trace=lambda d: None,
                calls=calls,
                max_calls=4,
                skill=skill_dir,
            )

            def _compile(subdir=None, retries=1):
                import model_call
                sk = skill_dir if subdir is None else skill_dir / subdir
                return model_call.call_skill(dump.parent, sk, _log, calls, kind="compile:dry", retries=retries, max_calls=4)

            ctx.compile = _compile
            ctx.rebuild = lambda wf, txt, subdir="rebuild": (None, [])

            print(f"\n=== DRY RUN {ek} (true={var}) ===")
            field = mp.build_plus(ctx)
            print(f"  -> compiled method={field.method} (match={field.method == var}), "
                  f"grasp={field.grasp_xy.round(3).tolist()} z={field.grasp_z:.3f}, "
                  f"cube={field.cube_xy.round(3).tolist()}, targ={field.target_xy.round(3).tolist()}")

            # Simulate grasp at compiled grasp_xy/grasp_z and test post-lift stage IK!
            q_grasp = mp._quat_yaw_pitch(field.grasp_yaw or 0.0, 0.0)
            q_seed = np.array([0.0, 0.0, 0.0, -np.pi * 4 / 8, 0.0, np.pi * 2 / 4, np.pi / 4])
            sol_g = kin.ik(np.array([field.grasp_xy[0], field.grasp_xy[1], field.grasp_z]), q_grasp, q_seed)
            assert sol_g is not None, f"IK failed at grasp for {var}"
            dummy_o = SimpleNamespace(p=np.array([field.grasp_xy[0], field.grasp_xy[1], 0.22]),
                                      rpy=np.array([-np.pi, 0.0, field.grasp_yaw or 0.0]))
            field._build_post_lift_stages(dummy_o)
            for st in field.stages:
                qt = st.target_quat if st.target_quat is not None else np.array([0.0, 1.0, 0.0, 0.0])
                sol = kin.ik(st.goal, qt, sol_g)
                ok_ik = sol is not None
                print(f"     stage {st.name:10s}: goal={st.goal.round(3).tolist()} ik_ok={ok_ik}")


if __name__ == "__main__":
    main()
