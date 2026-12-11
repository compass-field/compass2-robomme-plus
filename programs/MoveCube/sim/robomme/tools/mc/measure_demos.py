import json
from pathlib import Path
import sys
import h5py
import numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from tasks import plus_geo as pg

H5_PATH = "<PLUS_DEMOS_DIR>/h5/record_dataset_MoveCube.h5"


def dec(x):
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    return x


def analyze_phase(ep, t_start, t_end, label):
    ts = list(range(t_start, t_end))
    eef = np.array([ep[f"timestep_{t}/obs/eef_state"][()] for t in ts], dtype=float)
    grip = np.array([np.mean(ep[f"timestep_{t}/obs/gripper_state"][()]) for t in ts], dtype=float)
    is_close = np.array([bool(ep[f"timestep_{t}/obs/is_gripper_close"][()]) for t in ts])
    act_eef = np.array([ep[f"timestep_{t}/action/eef_action"][()] for t in ts], dtype=float)
    cmd_g = act_eef[:, -1]

    # Gripper close/open events
    events = []
    state = "open" if grip[0] > 0.025 else "closed"
    for i in range(1, len(ts)):
        if state == "open" and (cmd_g[i] < 0 or grip[i] < 0.032):
            if grip[i] < 0.032 or (i + 3 < len(ts) and grip[i + 3] < 0.032):
                events.append((ts[i], "close", eef[i].round(4).tolist(), round(float(grip[i]), 4)))
                state = "closed"
        elif state == "closed" and (cmd_g[i] > 0 and grip[i] > 0.028):
            events.append((ts[i], "open", eef[i].round(4).tolist(), round(float(grip[i]), 4)))
            state = "open"

    # Key waypoints: min z, max z, grasp steady grip, release, end
    dp = np.linalg.norm(np.diff(eef[:, :3], axis=0), axis=1)
    max_speed = float(dp.max()) if len(dp) else 0.0
    med_speed = float(np.median(dp)) if len(dp) else 0.0

    # Find grasp frame (first time grip settles < 0.030 and stops decreasing or is_close)
    grasp_idx = None
    for i in range(len(ts)):
        if grip[i] < 0.030:
            # check where grip stabilizes
            j = min(i + 10, len(ts) - 1)
            grasp_idx = j
            break

    print(f"  [{label}] frames={len(ts)} ({t_start}..{t_end-1}), z_range=[{eef[:,2].min():.4f}, {eef[:,2].max():.4f}], "
          f"grip_range=[{grip.min():.4f}, {grip.max():.4f}], dp_med={med_speed:.4f}, dp_max={max_speed:.4f}")
    print(f"    rpy_start={eef[0,3:].round(3).tolist()} rpy_min={eef[:,3:].min(axis=0).round(3).tolist()} rpy_max={eef[:,3:].max(axis=0).round(3).tolist()}")
    for ev in events[:10]:
        print(f"    event t={ev[0]} {ev[1]} eef={ev[2]} grip={ev[3]}")

    # Print sampled trajectory every ~10% of phase + around grasp/release
    sample_idx = sorted(set(np.linspace(0, len(ts) - 1, 15, dtype=int).tolist()))
    print("    traj samples (t, x, y, z, r, p, yw, grip, cmd_g, dp):")
    for i in sample_idx:
        d = dp[i - 1] if i > 0 else 0.0
        p = eef[i]
        print(f"      t={ts[i]:4d} xyz=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) rpy=({p[3]:+.2f},{p[4]:+.2f},{p[5]:+.2f}) g={grip[i]:.3f} cmd={cmd_g[i]:+.1f} dp={d:.4f}")

    # Detect objects at t_start with front+wrist
    fr_f = pg.frame_from_h5(ep[f"timestep_{t_start}"], "front", step=t_start)
    fr_w = pg.frame_from_h5(ep[f"timestep_{t_start}"], "wrist", step=t_start)
    sc_f = pg.detect(fr_f)
    sc_w = pg.detect(fr_w)
    sc_both = pg.detect_views([fr_f, fr_w])
    print(f"    objects at t={t_start}: front={len(sc_f.objects)}, wrist={len(sc_w.objects)}, merged={len(sc_both.objects)}")
    for ob in sc_both.objects:
        print(f"      #{ob.id} xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top:.3f} L={ob.length:.3f} W={ob.width:.3f} yaw={np.rad2deg(ob.yaw):+.0f} {ob.shape} {ob.kind} {ob.colour['name']}")
    for ob in sc_both.dropped:
        print(f"      [dropped] xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top:.3f} L={ob.length:.3f} W={ob.width:.3f} {ob.kind} {ob.colour['name']}")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            ep = f[ek]
            n = len([k for k in ep.keys() if k.startswith("timestep_")])
            variant = dec(ep["setup/variant"][()])
            seed = int(ep["setup/seed"][()])
            nv = sum(bool(ep[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
            print(f"\n================ {ek} variant={variant} seed={seed} nv={nv} ne={n-nv} ================")
            if nv > 0:
                analyze_phase(ep, 0, nv, "VIDEO")
            analyze_phase(ep, nv, n, "EXEC")


if __name__ == "__main__":
    main()
