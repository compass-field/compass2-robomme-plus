"""Offline validation of bus_plus perception & ContainerTracker on the 3 Plus H5 demos (no simulator)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import registry  # noqa: F401
from tasks.bus_plus import ContainerTracker, _classify_t0, _dist2d, parse_target_colors

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_ButtonUnmaskSwap.h5")


def obs_from_h5(g, ts_key, step):
    t = g[ts_key]
    obs = t["obs"]
    return SimpleNamespace(
        step=step,
        p=np.asarray(obs["eef_state"][()], dtype=float)[:3],
        rpy=np.asarray(obs["eef_state"][()], dtype=float)[3:6],
        q=np.asarray(obs["joint_state"][()], dtype=float),
        finger=float(np.mean(obs["gripper_state"][()])),
        cmd_gripper=1.0 if float(np.mean(obs["gripper_state"][()])) > 0.03 else -1.0,
        rgb=np.asarray(obs["front_rgb"][()]),
        wrist=np.asarray(obs["wrist_rgb"][()]),
        depth=np.asarray(obs["front_depth"][()]),
        extrinsic=np.asarray(obs["front_camera_extrinsic"][()], dtype=float),
        wrist_depth=np.asarray(obs["wrist_depth"][()]),
        wrist_extrinsic=np.asarray(obs["wrist_camera_extrinsic"][()], dtype=float),
        wrist_K=None,
    )


def main():
    f = h5py.File(H5_PATH, "r")
    for ep in sorted(f.keys()):
        g = f[ep]
        ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        n = len(ts)
        goal = g["setup/task_goal"][()][0]
        if isinstance(goal, bytes):
            goal = goal.decode()
        targets = parse_target_colors(goal)

        o0 = obs_from_h5(g, ts[0], 0)
        ff0 = pg.frame_from_obs(o0, "front")
        fw0 = pg.frame_from_obs(o0, "wrist")
        sf0 = pg.detect(ff0)
        occluders = [ob for ob in sf0.dropped if ob.kind == "tall"]
        both0 = pg.detect_views([ff0, fw0])
        btns, cubes, high = _classify_t0(both0)
        btns_xy = [np.asarray(b.xy, dtype=float) for b in btns]
        cube_dicts = [{"color": c.colour["name"], "xy": np.asarray(c.xy, dtype=float)} for c in cubes]

        ev_cols = ec.colours_found(cubes, needed=targets)
        tracker = ContainerTracker(cube_dicts, btns_xy, occluders, targets)

        # Find expert grasp steps for each target pick subgoal
        sgs = [g[ts[t]]["info/simple_subgoal"][()].decode() if isinstance(g[ts[t]]["info/simple_subgoal"][()], bytes) else str(g[ts[t]]["info/simple_subgoal"][()]) for t in range(n)]
        pick_grasps = []
        for idx_c, col in enumerate(targets):
            want = f"pick up the container that hides the {col} cube"
            steps_w = [i for i, s in enumerate(sgs) if s == want]
            if steps_w:
                # Expert closes gripper near end of pick subgoal
                grasp_t = max(steps_w[0], steps_w[-1] - 12)
                pick_grasps.append((col, steps_w[0], grasp_t, np.asarray(g[ts[grasp_t]]["obs/eef_state"][()], dtype=float)[:2]))

        # Simulate tracking step=0..n-1 every 2 steps (plus 9, 10, 11)
        holding_col = None
        errors_cm = []
        for t in range(1, n):
            sg = sgs[t]
            if "put down" in sg and tracker.holding_tid is None and holding_col is not None:
                cands = tracker.find_by_color(holding_col)
                if cands:
                    tracker.holding_tid = cands[0]["id"]
            elif "pick up" in sg and tracker.holding_tid is not None:
                tracker.tracks[tracker.holding_tid]["xy"] = np.asarray(g[ts[t-1]]["obs/eef_state"][()], dtype=float)[:2]
                tracker.tracks[tracker.holding_tid]["vel"] = np.zeros(2)
                tracker.holding_tid = None
                holding_col = None

            if t <= 15 or t % 2 == 0:
                ot = obs_from_h5(g, ts[t], t)
                tracker.update(ot, t)

            for col, t_start, t_grasp, expert_xy in pick_grasps:
                if t == t_start:
                    holding_col = col
                if t == t_grasp:
                    cands = tracker.find_by_color(col)
                    txy = cands[0]["xy"] if cands else np.array([99.0, 99.0])
                    err = float(np.linalg.norm(txy - expert_xy)) * 100.0
                    miss = cands[0]["miss"] if cands else -1
                    amb = cands[0]["ambiguous"] if cands else True
                    errors_cm.append((col, t_grasp, round(err, 2), miss, amb, np.round(txy, 3).tolist(), np.round(expert_xy, 3).tolist()))

        print(f"=== {ep} (targets={targets}, t_cover={tracker.t_cover}, occluders={len(occluders)}, t0_cols_ok={ev_cols[0]}) ===")
        print(f"  merges={len(tracker.merges)} close_events={len(tracker.close_events)}")
        for row in errors_cm:
            print(f"  pick {row[0]:5s} at t={row[1]:4d}: err={row[2]:5.2f} cm, miss={row[3]}, amb={row[4]}, track={row[5]} vs expert={row[6]}")


if __name__ == "__main__":
    main()
