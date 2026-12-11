import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from tasks import plus_geo as pg

H5_PATH = "<PLUS_DEMOS_DIR>/h5/record_dataset_MoveCube.h5"


def dec(x):
    return x.decode("utf-8", errors="replace") if isinstance(x, bytes) else x


def detailed_phase(ep, t0, t1, name):
    ts = list(range(t0, t1))
    eef = np.array([ep[f"timestep_{t}/obs/eef_state"][()] for t in ts], dtype=float)
    grip = np.array([np.mean(ep[f"timestep_{t}/obs/gripper_state"][()]) for t in ts], dtype=float)
    cmd = np.array([ep[f"timestep_{t}/action/eef_action"][-1] for t in ts], dtype=float)
    dp = np.linalg.norm(np.diff(eef[:, :3], axis=0), axis=1)

    # Scene detection with wide range & no tall drop
    fr_f = pg.frame_from_h5(ep[f"timestep_{t0}"], "front", step=t0)
    fr_w = pg.frame_from_h5(ep[f"timestep_{t0}"], "wrist", step=t0)
    sc = pg.detect_views([fr_f, fr_w], x_range=(-0.55, 0.45), y_range=(-0.55, 0.55), drop=("fragment",))
    print(f"  [{name}] t={t0}..{t1-1} ({len(ts)} steps), objs={len(sc.objects)}")
    for ob in sc.objects:
        print(f"    #{ob.id:2d} xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top:.3f} L={ob.length:.3f} W={ob.width:.3f} yaw={np.rad2deg(ob.yaw):+4.0f} {ob.shape:9s} {ob.kind:6s} {ob.colour['name']}")

    # Find close/open transitions and high-speed segments
    close_ts = [ts[i] for i in range(1, len(ts)) if cmd[i] < 0 and cmd[i - 1] >= 0]
    open_ts = [ts[i] for i in range(1, len(ts)) if cmd[i] > 0 and cmd[i - 1] <= 0]
    print(f"    cmd close at {close_ts}, open at {open_ts}")

    # Find fast motion segments (dp > 0.008) or pitch changes
    fast = [ts[i + 1] for i in range(len(dp)) if dp[i] > 0.008]
    if fast:
        # group contiguous
        groups = []
        for t in fast:
            if not groups or t > groups[-1][-1] + 5:
                groups.append([t, t])
            else:
                groups[-1][-1] = t
        print(f"    fast segments (dp>0.008): {groups}")
        for a, b in groups:
            ia, ib = a - t0 - 1, min(len(ts) - 1, b - t0 + 1)
            print(f"      t={a}..{b}: p {eef[ia,:3].round(3).tolist()} -> {eef[ib,:3].round(3).tolist()}, "
                  f"rpy {eef[ia,3:].round(2).tolist()} -> {eef[ib,3:].round(2).tolist()}, max_dp={dp[ia:ib].max():.4f}")

    # Print dwell / motion summary around close and end
    if close_ts:
        ic = close_ts[0] - t0
        # find when it finishes lifting after close
        post = eef[ic:]
        print(f"    at close t={close_ts[0]}: p={eef[ic,:3].round(3).tolist()} rpy={eef[ic,3:].round(3).tolist()} g={grip[ic]:.3f}")
    # Also check end-of-episode cube/target positions from t1-1
    sc_end = pg.detect(pg.frame_from_h5(ep[f"timestep_{t1-1}"], "front", step=t1-1),
                       x_range=(-0.55, 0.45), y_range=(-0.55, 0.55), drop=("fragment",))
    reds = [o for o in sc_end.objects if o.colour["name"] == "red" and o.length < 0.09]
    purps = [o for o in sc_end.objects if o.colour["name"] == "purple"]
    print(f"    end t={t1-1}: eef={eef[-1,:3].round(3).tolist()} rpy={eef[-1,3:].round(3).tolist()} g={grip[-1]:.3f} | reds={[(round(o.xy[0],3),round(o.xy[1],3)) for o in reds]} purps={[(round(o.xy[0],3),round(o.xy[1],3)) for o in purps]}")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            ep = f[ek]
            n = len([k for k in ep.keys() if k.startswith("timestep_")])
            variant = dec(ep["setup/variant"][()])
            nv = sum(bool(ep[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
            print(f"\n================ {ek} ({variant}) ================")
            detailed_phase(ep, 0, nv, "VID")
            detailed_phase(ep, nv, n, "EXE")


if __name__ == "__main__":
    main()
