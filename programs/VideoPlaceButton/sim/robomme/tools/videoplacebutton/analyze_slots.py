#!/usr/bin/env python3
"""Analyze fixed target slots, exact swap events, cube identities, and 512-frame subsampling on all 3 demos."""
import sys
from pathlib import Path
import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vpb/demos/h5/record_dataset_VideoPlaceButton.h5")


def get_static_slots(g, n_demo):
    """Detect targets, cubes, button from frame 0 and last demo frame (which have no active swaps)."""
    sc0 = pg.detect(pg.frame_from_h5(g["timestep_0"], "front"), h_min=0.004)
    sc1 = pg.detect(pg.frame_from_h5(g[f"timestep_{n_demo-1}"], "front"), h_min=0.004)
    def split_objs(sc):
        tgts = [o for o in sc.objects if o.top < 0.018 and o.area > 0.0025]
        cubes = [o for o in sc.objects if o.top >= 0.028 and o.area < 0.0032]
        btns = [o for o in sc.objects if o.top >= 0.020 and o.area >= 0.0035]
        return tgts, cubes, btns
    return split_objs(sc0), split_objs(sc1)


def project_xy(xy, K, ext, z=0.005):
    P = np.array([xy[0], xy[1], z, 1.0])
    cam = ext @ P
    u = K[0, 0] * cam[0] / cam[2] + K[0, 2]
    v = K[1, 1] * cam[1] / cam[2] + K[1, 2]
    return u, v


def ring_presence_score(rgb, depth_mm, ext, K, slot_xy, ring_rgb_ref, robot_mask=None):
    """Check if a target ring is present at slot_xy using both depth height (3..12mm) and RGB similarity."""
    # Backproject or project a small patch around slot_xy
    u, v = project_xy(slot_xy, K, ext, z=0.004)
    ui, vi = int(round(u)), int(round(v))
    H, W = rgb.shape[:2]
    r = 6
    u0, u1 = max(0, ui - r), min(W, ui + r + 1)
    v0, v1 = max(0, vi - r), min(H, vi + r + 1)
    patch_rgb = rgb[v0:v1, u0:u1].astype(float)
    # Check robot occlusion
    if robot_mask is not None:
        rm = robot_mask[v0:v1, u0:u1]
        if rm.mean() > 0.45:
            return None  # occluded by robot
    # Compare color to ring_rgb_ref OR check white concentric ring pixels (high brightness, low sat)
    # Ring has both colored bands (close to ring_rgb_ref) and white bands!
    # Also check table color vs non-table color (table is brown wood)
    d_col = np.linalg.norm(patch_rgb - ring_rgb_ref[None, None, :], axis=2)
    frac_ring_col = float((d_col < 55.0).mean())
    # White band pixels: R,G,B all > 180 and max-min < 35
    is_white = (patch_rgb.min(axis=2) > 175) & ((patch_rgb.max(axis=2) - patch_rgb.min(axis=2)) < 45)
    frac_white = float(is_white.mean())
    return frac_ring_col + frac_white


def analyze_episode(ep_name, g):
    n = int(g.attrs["frames"])
    n_demo = int(g.attrs["demonstration_frames"])
    diff = g["setup"]["difficulty"][()].decode()
    goal = g["setup"]["task_goal"][0].decode()
    K = np.asarray(g["setup"]["front_camera_intrinsic"][()], dtype=float)
    ext = np.asarray(g["timestep_0"]["obs"]["front_camera_extrinsic"][()], dtype=float)

    (tgts0, cubes0, btns0), (tgts1, cubes1, btns1) = get_static_slots(g, n_demo)
    slots = np.array([o.xy for o in tgts0], dtype=float)
    ring_rgb = np.median([o.colour["rgb"] for o in tgts0], axis=0)

    print(f"\n==================== {ep_name} ({diff}) ====================")
    print(f"goal: {goal}")
    print(f"slots ({len(slots)}), ring_rgb={ring_rgb.round(1).tolist()}:")
    for i, s in enumerate(slots):
        u, v = project_xy(s, K, ext)
        print(f"  S{i}: xy=({s[0]:+.3f},{s[1]:+.3f}) uv=({u:.1f},{v:.1f})")
    print(f"cubes ({len(cubes0)}):")
    for i, c in enumerate(cubes0):
        print(f"  C{i}: {c.colour['name']:6s} xy=({c.xy[0]:+.3f},{c.xy[1]:+.3f})")
    print(f"button: xy=({btns0[0].xy[0]:+.3f},{btns0[0].xy[1]:+.3f})")

    # Compute slot presence at every frame (stride=2 for full precision!)
    stride = 2
    ts_list = list(range(0, n_demo, stride))
    scores = np.full((len(ts_list), len(slots)), np.nan)
    eefs = np.zeros((len(ts_list), 3))
    grips = np.zeros(len(ts_list))

    # Also compute table background RGB at each slot by checking patch during vacant frames? No, score directly!
    for idx_t, t in enumerate(ts_list):
        obs = g[f"timestep_{t}"]["obs"]
        rgb = obs["front_rgb"][()]
        depth = obs["front_depth"][()][..., 0]
        q = obs["joint_state"][()]
        eef = obs["eef_state"][()][:3]
        eefs[idx_t] = eef
        grips[idx_t] = float(obs["gripper_state"][()][0])
        # Build quick robot mask in world coords using plus_geo
        world = pg.backproject(depth, ext, K)
        rm = pg.robot_mask(world, q, eef=eef, margin=0.02)
        for s_i, s_xy in enumerate(slots):
            sc_val = ring_presence_score(rgb, depth, ext, K, s_xy, ring_rgb, rm)
            if sc_val is not None:
                scores[idx_t, s_i] = sc_val

    # Check baseline scores at t=0
    print(f"t=0 presence scores: {np.round(scores[0], 2).tolist()}")
    # A slot is "vacant" when score < 0.08 (and not occluded by robot and not covered by a cube!)
    # Check if cube is on a slot: height at slot > 0.025 -> occupied by cube (so ring center is covered by cube, NOT vacant!)
    vacant = np.zeros((len(ts_list), len(slots)), dtype=bool)
    for idx_t, t in enumerate(ts_list):
        obs = g[f"timestep_{t}"]["obs"]
        depth = obs["front_depth"][()][..., 0]
        world = pg.backproject(depth, ext, K)
        for s_i, s_xy in enumerate(slots):
            if np.isnan(scores[idx_t, s_i]):
                continue
            u, v = project_xy(s_xy, K, ext, z=0.004)
            ui, vi = int(round(u)), int(round(v))
            patch_z = world[max(0,vi-4):min(256,vi+5), max(0,ui-4):min(256,ui+5), 2]
            z90 = float(np.nanpercentile(patch_z, 90)) if np.isfinite(patch_z).any() else 0.0
            # Vacant if low ring score AND low height (< 0.022, i.e., no cube sitting on it!)
            if scores[idx_t, s_i] < 0.12 and z90 < 0.022:
                vacant[idx_t, s_i] = True

    # Find contiguous vacancy windows per slot
    slot_windows = []
    for s_i in range(len(slots)):
        in_w, w0 = False, 0
        for idx_t in range(len(ts_list)):
            if vacant[idx_t, s_i] and not in_w:
                in_w, w0 = True, ts_list[idx_t]
            elif (not vacant[idx_t, s_i] or idx_t == len(ts_list) - 1) and in_w:
                w1 = ts_list[idx_t - 1] if not vacant[idx_t, s_i] else ts_list[idx_t]
                if w1 - w0 >= 10:  # at least 10 frames vacant
                    slot_windows.append((w0, w1, s_i))
                in_w = False
    slot_windows.sort()
    print(f"\n--- Slot Vacancy Windows ({len(slot_windows)} total) ---")
    for w0, w1, s_i in slot_windows:
        sg0 = g[f"timestep_{w0}"]["info"]["simple_subgoal"][()].decode()
        print(f"  S{s_i} vacant t={w0:4d}..{w1:4d} (dur={w1-w0:3d}) | {sg0}")

    # Group overlapping vacancy windows into swap events!
    events = []
    for w0, w1, s_i in slot_windows:
        placed = False
        for ev in events:
            if abs(w0 - ev["t0"]) <= 12 and abs(w1 - ev["t1"]) <= 12:
                ev["slots"].append(s_i)
                ev["t0"] = min(ev["t0"], w0)
                ev["t1"] = max(ev["t1"], w1)
                placed = True
                break
        if not placed:
            events.append({"t0": w0, "t1": w1, "slots": [s_i]})

    print(f"\n--- Grouped Swap Events ({len(events)} total) ---")
    for idx_e, ev in enumerate(events):
        print(f"  Swap #{idx_e:2d}: t={ev['t0']:4d}..{ev['t1']:4d} (dur={ev['t1']-ev['t0']:3d}) slots={sorted(ev['slots'])}")

    # Now trace which slot the target cube was placed on, and apply all swaps after that placement!
    # Check execution target from H5 exec phase
    exec_eef = np.array([g[f"timestep_{t}"]["obs"]["eef_state"][()][:3] for t in range(n_demo, n)])
    exec_grip = np.array([g[f"timestep_{t}"]["obs"]["gripper_state"][()][0] for t in range(n_demo, n)])
    # Find exec release
    rel_idx = [i for i in range(1, len(exec_grip)) if exec_grip[i-1] < 0.030 and exec_grip[i] >= 0.030]
    exec_rel_xy = exec_eef[rel_idx[0], :2]
    exec_slot = int(np.argmin(np.linalg.norm(slots - exec_rel_xy, axis=1)))
    print(f"\nEXEC ground-truth release xy=({exec_rel_xy[0]:+.3f},{exec_rel_xy[1]:+.3f}) -> Slot S{exec_slot} (err={np.linalg.norm(slots[exec_slot]-exec_rel_xy):.3f}m)")

    # Check if ANY cube moved during execution or if targets moved during execution
    ex_vac = []
    for t in range(n_demo, n, 5):
        obs = g[f"timestep_{t}"]["obs"]
        rgb = obs["front_rgb"][()]
        depth = obs["front_depth"][()][..., 0]
        world = pg.backproject(depth, ext, K)
        rm = pg.robot_mask(world, obs["joint_state"][()], eef=obs["eef_state"][()][:3], margin=0.02)
        for s_i, s_xy in enumerate(slots):
            sc_val = ring_presence_score(rgb, depth, ext, K, s_xy, ring_rgb, rm)
            if sc_val is not None and sc_val < 0.12:
                u, v = project_xy(s_xy, K, ext, z=0.004)
                ui, vi = int(round(u)), int(round(v))
                pz = world[max(0,vi-4):min(256,vi+5), max(0,ui-4):min(256,ui+5), 2]
                z90 = float(np.nanpercentile(pz, 90)) if np.isfinite(pz).any() else 0.0
                if z90 < 0.022:
                    ex_vac.append((t - n_demo, s_i, round(sc_val, 3)))
    print(f"EXEC vacant slots check: {ex_vac[:10]} (total={len(ex_vac)})")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_episode(ep, f[ep])


if __name__ == "__main__":
    main()
