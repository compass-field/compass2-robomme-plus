"""Offline synthetic video-stress benchmark for VideoRepick build_plus (0 Plus starts).

Tests compile_target, FixedSetTracker, wrist fallback, tall_occluder, depth noise,
subsampled fast motion (2x step skip), forced ambiguity -> AnswerSheet model call,
and graceful offline fallback when the model broker is unreachable.
"""
import os, sys, time
from pathlib import Path
import h5py, numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from plus_run import PlusContext
from tasks import registry  # noqa: F401
from tasks.videorepick_plus import build_plus
from tools.vr.inject import _ray_box_patch


def _load_ep(ep_name, stride=1, max_frames=512):
    f = h5py.File("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoRepick.h5", "r")
    g = f[ep_name]
    n = len([k for k in g.keys() if k.startswith("timestep_")])
    nv = sum(bool(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
    goal_raw = g["setup/task_goal"][()]
    goal = goal_raw[0].decode() if isinstance(goal_raw[0], bytes) else str(goal_raw[0])
    raw_idx = np.arange(0, nv, stride)
    if len(raw_idx) > max_frames:
        raw_idx = raw_idx[np.linspace(0, len(raw_idx) - 1, max_frames).round().astype(int)]
    raw_idx = np.unique(np.append(raw_idx, nv - 1))
    video = []
    for k in raw_idx:
        o = g[f"timestep_{int(k)}/obs"]
        video.append({
            "rgb": np.asarray(o["front_rgb"][()]).copy(),
            "depth": np.asarray(o["front_depth"][()], dtype=float).copy(),
            "extrinsic": np.asarray(o["front_camera_extrinsic"][()], dtype=float).copy(),
            "intrinsics": None,
            "wrist": np.asarray(o["wrist_rgb"][()]).copy(),
            "wrist_depth": np.asarray(o["wrist_depth"][()], dtype=float).copy(),
            "wrist_extrinsic": np.asarray(o["wrist_camera_extrinsic"][()], dtype=float).copy(),
            "wrist_intrinsics": None,
            "eef": np.asarray(o["eef_state"][()], dtype=float).copy(),
            "finger": float(np.mean(o["gripper_state"][()])),
        })
    p0_raw = g[f"timestep_{nv}/obs"]
    p0 = {
        "rgb": np.asarray(p0_raw["front_rgb"][()]).copy(),
        "depth": np.asarray(p0_raw["front_depth"][()], dtype=float).copy(),
        "extrinsic": np.asarray(p0_raw["front_camera_extrinsic"][()], dtype=float).copy(),
        "intrinsics": None,
        "wrist": np.asarray(p0_raw["wrist_rgb"][()]).copy(),
        "wrist_depth": np.asarray(p0_raw["wrist_depth"][()], dtype=float).copy(),
        "wrist_extrinsic": np.asarray(p0_raw["wrist_camera_extrinsic"][()], dtype=float).copy(),
        "wrist_intrinsics": None,
    }
    eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(n)], dtype=float)
    fins = np.array([np.mean(g[f"timestep_{t}/obs/gripper_state"][()]) for t in range(n)], dtype=float)
    ex_grasp = next(t for t in range(nv, n) if fins[t] < 0.035)
    gt_xy = eefs[ex_grasp, :2]
    f.close()
    return goal, video, p0, gt_xy


def _run_case(name, ep_name, stride=1, corrupt_mid=False, depth_noise=0.0, front_occ=False, broker_ok=True):
    goal, video, p0, gt_xy = _load_ep(ep_name, stride=stride)
    rng = np.random.default_rng(42)
    if front_occ:
        lo, hi = np.array([0.08, -0.25, 0.0]), np.array([0.14, 0.25, 0.35])
        for fr in video + [p0]:
            fr["rgb"], fr["depth"] = _ray_box_patch(fr["rgb"], fr["depth"], fr["extrinsic"], lo, hi)
    if depth_noise > 0:
        for fr in video + [p0]:
            for dk in ("depth", "wrist_depth"):
                d = fr[dk]
                fr[dk] = np.where(d > 0, np.clip(d + rng.normal(0.0, depth_noise, d.shape), 1.0, 20000.0), d)
    if corrupt_mid:
        # Corrupt mid-video tracking frames so FixedSetTracker marks ambig / lost -> exercises AnswerSheet fallback
        s, e = int(0.45 * len(video)), int(0.85 * len(video))
        for k in range(s, e):
            video[k]["depth"][:] = 0.0
            video[k]["wrist_depth"][:] = 0.0
            video[k]["rgb"][:] = 120
            video[k]["wrist"][:] = 120

    old_broker = os.environ.get("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
    os.environ["COMPASS_LLM_BROKER"] = old_broker if broker_ok else "http://127.0.0.1:19999"
    os.environ["COMPASS_LLM_BROKER_INLINE"] = "1"

    out = Path(f"<WORK_DIR>/ana/stress_video/{name}")
    out.mkdir(parents=True, exist_ok=True)
    ctx = PlusContext(
        task="VideoRepick", spec=registry.get("VideoRepick"), out=out, dump=out / "dump",
        instruction=goal, reset=p0, episode=None, step_limit=1000, regions=[],
        video_len=len(video), opts={"max_model_calls": 4, "reserve_steps": 140},
        log=lambda m: None, trace=None, max_calls=4, video=video,
    )
    t0 = time.time()
    fld = build_plus(ctx)
    dt = time.time() - t0
    os.environ["COMPASS_LLM_BROKER"] = old_broker
    err = float(np.hypot(fld.target_xy[0] - gt_xy[0], fld.target_xy[1] - gt_xy[1]))
    stats = fld.sheet.stats(); c, fl = stats['calls'], stats['failed']
    print(f"{name:24s} err={err:.4f}m calls={c} fail={fl} unc={fld.uncertain} dt={dt:.1f}s")
    return err, stats


if __name__ == "__main__":
    cases = [
        ("ep0_fast2x", "episode_0", 4, False, 0.0, False, True),
        ("ep1_fast2x", "episode_1", 4, False, 0.0, False, True),
        ("ep2_front_wall_dnoise", "episode_2", 2, False, 4.0, True, True),
        ("ep0_dnoise_5mm", "episode_0", 2, False, 5.0, False, True),
        ("ep0_ambig_model", "episode_0", 2, True, 0.0, False, True),
        ("ep0_ambig_nobroker", "episode_0", 2, True, 0.0, False, False),
    ]
    for c in cases:
        _run_case(*c)
