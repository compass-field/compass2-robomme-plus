import sys, time
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import vus_tracker as vt
from plus_episode import parse_packet

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmaskSwap.h5")
f = h5py.File(H5_PATH, "r")

def h5_to_pkt(g, idx):
    o = g["obs"]
    return {
        "rgb": np.asarray(o["front_rgb"][()]),
        "wrist": np.asarray(o["wrist_rgb"][()]),
        "depth": np.asarray(o["front_depth"][()], dtype=float),
        "wrist_depth": np.asarray(o["wrist_depth"][()], dtype=float),
        "extrinsic": np.asarray(o["front_camera_extrinsic"][()], dtype=float),
        "wrist_extrinsic": np.asarray(o["wrist_camera_extrinsic"][()], dtype=float),
        "joints": np.asarray(o["joint_state"][()], dtype=float),
        "eef": np.asarray(o["eef_state"][()], dtype=float),
        "finger": float(np.asarray(o["gripper_state"][()]).ravel()[0]),
        "src_index": idx,
    }

for ep_name in sorted(f.keys()):
    e = f[ep_name]
    s = e["setup"]
    goal = s["task_goal"][()]
    if isinstance(goal, (bytes, np.bytes_)): goal = goal.decode()
    elif isinstance(goal, np.ndarray): goal = str(goal.tolist()[0] if goal.ndim else goal.item())
    if goal.startswith("[b"):
        import ast
        goal = ast.literal_eval(goal)[0].decode()
    ts = sorted([int(k.split("_")[1]) for k in e.keys() if k.startswith("timestep_")])
    n = len(ts)
    nv = sum(bool(e[f"timestep_{t}/info/is_video_demo"][()]) for t in ts)

    # Simulate 512-frame uniform sampling of conditioning video, just like Plus live sim!
    sample_idx = np.unique(np.round(np.linspace(0, nv - 1, 512)).astype(int))
    t0 = time.time()
    vid_pkts = [h5_to_pkt(e[f"timestep_{int(i)}"], int(i)) for i in sample_idx]
    reset_pkt = h5_to_pkt(e[f"timestep_{nv}"], nv)
    res = vt.analyze_video(vid_pkts, reset_pkt, goal, log=print)
    dt_compile = time.time() - t0

    # Simulate execution steps ex=1..75 (until settled)
    tr = res["tracker"]
    fast = res["fast_detector"]
    for ex in range(1, 75):
        pkt = h5_to_pkt(e[f"timestep_{nv + ex}"], nv + ex)
        dets = fast.detect(vt._to_frame(pkt, "front", ex), vt._to_frame(pkt, "wrist", ex))
        tr.step(dets, src_idx=nv + ex)

    # Find ground truth expert grasp XY for each pick subgoal in execution!
    grips = np.array([float(np.mean(e[f"timestep_{t}/obs/gripper_state"])) for t in range(nv, n)])
    eefs = np.array([np.array(e[f"timestep_{t}/obs/eef_state"], dtype=float) for t in range(nv, n)])
    sgs = []
    for t in range(nv, n):
        v = e[f"timestep_{t}/info/simple_subgoal"][()]
        sgs.append(v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v))
    expert_picks = []
    for ex in range(1, len(grips)):
        if grips[ex - 1] > 0.025 and grips[ex] <= 0.025:
            expert_picks.append((ex, sgs[ex], eefs[ex, :2].copy()))

    print(f"=== {ep_name} (512-vid compile {dt_compile:.2f}s, uncertain={res[chr(117)+chr(110)+chr(99)+chr(101)+chr(114)+chr(116)+chr(97)+chr(105)+chr(110)]}) ===")
    print("  reqs:", res["requests"])
    # Check each target request against expert picks
    picked_ids = set()
    for req in res["requests"]:
        cands = [(tid, tdata["xy"], tdata["cube"]) for tid, tdata in tr.tracks.items()
                 if tid not in picked_ids and tdata["cube"] is not None and vt.colour_matches(req["colour"], tdata["cube"])[0]]
        print(f"  req {req[chr(99)+chr(111)+chr(108)+chr(111)+chr(117)+chr(114)]} ({req[chr(109)+chr(111)+chr(100)+chr(101)]}): {len(cands)} tracked cand(s) -> {[(tid, np.round(xy,3).tolist()) for tid, xy, _ in cands]}")
        for tid, _, _ in cands:
            picked_ids.add(tid)
    for ex, sg, exy in expert_picks:
        # Nearest tracked container to expert grasp xy
        best_tid, best_d = min(((tid, float(np.linalg.norm(t["xy"] - exy))) for tid, t in tr.tracks.items()), key=lambda x: x[1])
        best_col = tr.tracks[best_tid]["cube"]["hue_colour"] if tr.tracks[best_tid]["cube"] else "empty"
        print(f"  EXPERT grasp ex={ex} sg={sg!r} xy={np.round(exy,3).tolist()} -> nearest track {best_tid} (dist={best_d:.3f}m, col={best_col})")
