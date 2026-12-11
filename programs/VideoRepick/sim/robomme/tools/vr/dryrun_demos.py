"""Offline dry run of videorepick_plus.build_plus on the 3 released Plus demos (0 starts)."""
import sys, time
from pathlib import Path
import h5py, numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from plus_run import PlusContext
from tasks import registry  # noqa: F401
from tasks.videorepick_plus import build_plus

f = h5py.File("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoRepick.h5", "r")
for ep in ("episode_0", "episode_1", "episode_2"):
    g = f[ep]
    n = len([k for k in g.keys() if k.startswith("timestep_")])
    nv = sum(bool(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
    goal_raw = g["setup/task_goal"][()]
    goal = goal_raw[0].decode() if isinstance(goal_raw[0], bytes) else str(goal_raw[0])

    # Simulate Plus <= 512 uniform sampling of conditioning video
    idx = np.unique(np.linspace(0, nv - 1, min(512, nv)).round().astype(int))
    video = []
    for k in idx:
        o = g[f"timestep_{int(k)}/obs"]
        video.append({
            "rgb": np.asarray(o["front_rgb"][()]),
            "depth": np.asarray(o["front_depth"][()], dtype=float),
            "extrinsic": np.asarray(o["front_camera_extrinsic"][()], dtype=float),
            "intrinsics": None,
            "wrist": np.asarray(o["wrist_rgb"][()]),
            "wrist_depth": np.asarray(o["wrist_depth"][()], dtype=float),
            "wrist_extrinsic": np.asarray(o["wrist_camera_extrinsic"][()], dtype=float),
            "wrist_intrinsics": None,
            "joints": np.asarray(o["joint_state"][()], dtype=float)[:7],
            "eef": np.asarray(o["eef_state"][()], dtype=float)[:6],
            "finger": float(np.mean(o["gripper_state"][()])),
            "src_index": int(k),
        })
    orst = g[f"timestep_{nv}/obs"]
    reset = {
        "rgb": np.asarray(orst["front_rgb"][()]),
        "depth": np.asarray(orst["front_depth"][()], dtype=float),
        "extrinsic": np.asarray(orst["front_camera_extrinsic"][()], dtype=float),
        "intrinsics": None,
        "wrist": np.asarray(orst["wrist_rgb"][()]),
        "wrist_depth": np.asarray(orst["wrist_depth"][()], dtype=float),
        "wrist_extrinsic": np.asarray(orst["wrist_camera_extrinsic"][()], dtype=float),
        "wrist_intrinsics": None,
        "joints": np.asarray(orst["joint_state"][()], dtype=float)[:7],
        "eef": np.asarray(orst["eef_state"][()], dtype=float)[:6],
        "finger": float(np.mean(orst["gripper_state"][()])),
    }

    # Ground-truth exec grasp1 from eef/finger only for checking accuracy
    eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(n)], dtype=float)
    fins = np.array([np.mean(g[f"timestep_{t}/obs/gripper_state"][()]) for t in range(n)], dtype=float)
    ex_grasp = next(t for t in range(nv, n) if fins[t] < 0.035)
    gt_xy = eefs[ex_grasp, :2]

    out_dir = Path(f"<WORK_DIR>/ana/dryrun/{ep}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = PlusContext(
        task="VideoRepick", spec=registry.get("VideoRepick"), out=out_dir, dump=out_dir,
        instruction=goal, reset=reset, episode=None, step_limit=1000, regions=[],
        video_len=len(video), opts={"max_model_calls": 4, "reserve_steps": 140},
        log=print, trace=lambda d: None, video=video, max_calls=4,
    )
    t0 = time.time()
    field = build_plus(ctx)
    dt = time.time() - t0
    err = float(np.linalg.norm(field.target_xy - gt_xy))
    print(f"DRYRUN {ep}: build_s={dt:.1f} target={np.round(field.target_xy,3).tolist()} gt={np.round(gt_xy,3).tolist()} err={err:.4f}m button={np.round(field.button_xy,3).tolist()} calls={len(ctx.calls)} uncertain={field.uncertain}")
