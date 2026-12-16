#!/usr/bin/env python3
"""Offline kinematic & IK verification of MoveCubeField planned motions on all 5 Plus H5 demos (0 starts)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from plus_episode import PlusKinematics
from tasks.mc_field import check_pose_ik, pick_joint7_safe_yaw, quat_from_pitch_yaw, wrap_pi
from tasks.mc_perception import parse_scene
from tasks.mc_video import analyze_conditioning_video, build_candidates
from tools.mc.test_plus_demos import load_demo_dict

H5_PATH = Path("<DEV_ROOT>/mc/demos/h5/record_dataset_MoveCube.h5")


class DummyEp:
    def __init__(self, kin):
        self.kin = kin


with h5py.File(H5_PATH, "r") as f:
    kin = PlusKinematics()
    ep = DummyEp(kin)
    for epk in sorted(f.keys()):
        g = f[epk]
        var = g["setup/variant"][()].decode() if isinstance(g["setup/variant"][()], bytes) else str(g["setup/variant"][()])
        Kf = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
        Kw = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
        ts = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestep_"))
        demo_ts = [i for i in ts if bool(g[f"timestep_{i}/info/is_video_demo"][()])]
        exec_ts = [i for i in ts if not bool(g[f"timestep_{i}/info/is_video_demo"][()])]

        o0 = g[f"timestep_{exec_ts[0]}/obs"]
        q0 = np.asarray(o0["joint_state"][()], dtype=float)
        eef0 = np.asarray(o0["eef_state"][()], dtype=float)
        kin.calibrate(q0, eef0[:3])

        sc = parse_scene(o0["front_rgb"][()], o0["front_depth"][()][..., 0], o0["front_camera_extrinsic"][()],
                         o0["wrist_rgb"][()], o0["wrist_depth"][()][..., 0], o0["wrist_camera_extrinsic"][()], Kf, Kw)
        cands = build_candidates(sc)
        demo_d = load_demo_dict(g, demo_ts)
        va = analyze_conditioning_video(demo_d, sc, Kf, Kw)
        bound = next((c for c in cands if c.kind == va.method), None)

        # Actual expert exec grasp/action reference
        exec_eef = np.array([g[f"timestep_{i}/obs/eef_state"][()] for i in exec_ts])
        exec_ja = np.array([g[f"timestep_{i}/action/joint_action"][()] for i in exec_ts])
        c_idx = next((r for r in range(1, len(exec_ts)) if exec_ja[r, -1] < 0 and exec_ja[r - 1, -1] > 0), 0)
        exp_grasp = exec_eef[c_idx]

        print(f"\n=== DRYRUN {epk} ({var}) -> pred={va.method} ===")
        assert bound is not None, f"missing bound for {epk}"
        print(f"  bound={bound.desc}")
        print(f"  expert grasp eef={np.round(exp_grasp, 3).tolist()}")

        if var in ("hook", "poke", "scoop"):
            t = bound.obj
            z_g = 0.026 if var == "scoop" else 0.016
            p_g = np.array([t.handle_xy[0], t.handle_xy[1], z_g])
            tcp_y, flip = pick_joint7_safe_yaw(ep, p_g, t.yaw, q0, prefer_zero_flip=(var == "scoop"))
            sol_g = check_pose_ik(ep, p_g, quat_from_pitch_yaw(0.0, tcp_y), q0)
            print(f"  GRASP IK: ok={sol_g is not None} tcp_y={tcp_y:+.3f} (exp={exp_grasp[5]:+.3f}) flip={flip:.2f} j7={sol_g[6] if sol_g is not None else None}")
            if var == "hook":
                dir_ct = (sc.target_xy - sc.cube_xy) / np.linalg.norm(sc.target_xy - sc.cube_xy)
                L_pull = max(0.14, t.tip_dist - 0.032)
                tcp_s = sc.cube_xy + L_pull * dir_ct
                tcp_e = sc.target_xy + L_pull * dir_ct
                u_rod = -dir_ct
                y_act = wrap_pi(math.atan2(u_rod[1], u_rod[0]) + flip)
                s_s = check_pose_ik(ep, np.array([tcp_s[0], tcp_s[1], 0.024]), quat_from_pitch_yaw(0.0, y_act), sol_g)
                s_e = check_pose_ik(ep, np.array([tcp_e[0], tcp_e[1], 0.024]), quat_from_pitch_yaw(0.0, y_act), s_s if s_s is not None else sol_g)
                print(f"  HOOK PULL IK: start={np.round(tcp_s,3).tolist()} ok_s={s_s is not None} end={np.round(tcp_e,3).tolist()} ok_e={s_e is not None} y_act={y_act:+.3f}")
            elif var == "poke":
                dir_ct = (sc.target_xy - sc.cube_xy) / np.linalg.norm(sc.target_xy - sc.cube_xy)
                L_push = t.tip_dist + 0.036
                for deg in (0, 12, -12, 24, -24, 36, -36, 48, -48):
                    ang = math.atan2(dir_ct[1], dir_ct[0]) + math.radians(deg)
                    u = np.array([math.cos(ang), math.sin(ang)])
                    tcp_s = sc.cube_xy - L_push * u
                    tcp_e = sc.target_xy - L_push * u
                    y_act = wrap_pi(ang + flip)
                    s_s = check_pose_ik(ep, np.array([tcp_s[0], tcp_s[1], 0.023]), quat_from_pitch_yaw(0.0, y_act), sol_g)
                    s_e = check_pose_ik(ep, np.array([tcp_e[0], tcp_e[1], 0.023]), quat_from_pitch_yaw(0.0, y_act), s_s) if s_s is not None else None
                    hits = int(sc.ramp.contains_xy(np.linspace(tcp_s, tcp_e, 5), margin=0.025).sum()) if sc.ramp else 0
                    if s_s is not None and s_e is not None and hits == 0:
                        print(f"  POKE PUSH IK: deg={deg:+d} start={np.round(tcp_s,3).tolist()} end={np.round(tcp_e,3).tolist()} y_act={y_act:+.3f} ramp_hits=0 OK!")
                        break
            elif var == "scoop":
                u_load = sc.ramp.uphill
                y_load = wrap_pi(math.atan2(u_load[1], u_load[0]) + flip)
                psign = -1.0 if flip > 1.0 else 1.0
                tcp_s = sc.cube_xy - (t.tip_dist + 0.060) * u_load
                s_s = check_pose_ik(ep, np.array([tcp_s[0], tcp_s[1], 0.048]), quat_from_pitch_yaw(0.13 * psign, y_load), sol_g)
                s_toe = float(np.dot(sc.ramp.toe_xy, u_load))
                s_tcp_g = max(float(np.dot(sc.cube_xy, u_load)) + 0.04, s_toe + 0.018) - t.tip_dist
                perp_l = np.array([-u_load[1], u_load[0]])
                tcp_l = s_tcp_g * u_load + float(np.dot(sc.cube_xy, perp_l)) * perp_l
                s_l = check_pose_ik(ep, np.array([tcp_l[0], tcp_l[1], 0.048]), quat_from_pitch_yaw(0.18 * psign, y_load), s_s if s_s is not None else sol_g)
                print(f"  SCOOP LOAD IK: tcp_s={np.round(tcp_s,3).tolist()} ok_s={s_s is not None} tcp_l={np.round(tcp_l,3).tolist()} ok_l={s_l is not None} y_load={y_load:+.3f}")

        elif var == "ball":
            b = bound.obj
            ramp = sc.ramp
            p_g = np.array([b.xy[0], b.xy[1], b.radius + 0.002])
            sol_g = check_pose_ik(ep, p_g, quat_from_pitch_yaw(0.0, np.pi / 2), q0)
            dist_ct = float(np.linalg.norm(sc.target_xy - sc.cube_xy))
            dir_ct = (sc.target_xy - sc.cube_xy) / dist_ct
            lat_cube = float(np.dot(sc.cube_xy - ramp.toe_xy, ramp.perp))
            alpha = math.asin(float(np.clip(ramp.downhill[0]*dir_ct[1] - ramp.downhill[1]*dir_ct[0], -0.7, 0.7)))
            b_steer = -float(np.clip(0.038 * math.sin(2.0 * alpha), -0.020, 0.020))
            lat_rel = lat_cube + b_steer
            h_drop = va.h_drop_demo * (dist_ct / max(va.dist_demo_ct, 0.05))
            s_rel = float(np.clip(h_drop / ramp.slope, 0.03, ramp.length_xy - 0.022))
            xy_rel = ramp.toe_xy + s_rel * ramp.uphill + lat_rel * ramp.perp
            z_rel = ramp.z_at(xy_rel) + b.radius + 0.004
            ry = math.atan2(ramp.downhill[1], ramp.downhill[0])
            tcp_y, _ = pick_joint7_safe_yaw(ep, np.array([xy_rel[0], xy_rel[1], z_rel]), ry, sol_g)
            sol_r = check_pose_ik(ep, np.array([xy_rel[0], xy_rel[1], z_rel]), quat_from_pitch_yaw(0.0, tcp_y), sol_g)
            # Compare to actual expert release
            o_idx = next((r for r in range(c_idx + 5, len(exec_ts)) if exec_ja[r, -1] > 0), len(exec_ts) - 1)
            exp_rel = exec_eef[o_idx]
            print(f"  BALL GRASP IK: ok={sol_g is not None}; RELEASE IK: ok={sol_r is not None}")
            print(f"  BALL RELEASE PLAN: xy={np.round(xy_rel,3).tolist()} z={z_rel:.3f} (h_drop={h_drop:.4f}, lat={lat_rel:+.4f})")
            print(f"  BALL EXPERT REL  : xy={np.round(exp_rel[:2],3).tolist()} z={exp_rel[2]:.3f}")

        elif var == "cue":
            c = bound.obj
            park_ang = math.atan2(c.parked_dir[1], c.parked_dir[0])
            p_g = np.array([c.grip_xy[0], c.grip_xy[1], c.grip_z])
            tcp_y, flip = pick_joint7_safe_yaw(ep, p_g, park_ang, q0)
            sol_g = check_pose_ik(ep, p_g, quat_from_pitch_yaw(0.0, tcp_y), q0)
            u_pc = (sc.cube_xy - c.pivot_xy) / np.linalg.norm(sc.cube_xy - c.pivot_xy)
            th_aim = math.atan2(u_pc[1], u_pc[0])
            xy_aim = c.pivot_xy - c.grip_radius * u_pc
            sol_a = check_pose_ik(ep, np.array([xy_aim[0], xy_aim[1], c.grip_z]), quat_from_pitch_yaw(0.0, wrap_pi(th_aim + flip)), sol_g)
            xy_end = xy_aim + 0.085 * u_pc
            sol_e = check_pose_ik(ep, np.array([xy_end[0], xy_end[1], c.grip_z]), quat_from_pitch_yaw(0.0, wrap_pi(th_aim + flip)), sol_a if sol_a is not None else sol_g)
            dist_ct = float(np.linalg.norm(sc.target_xy - sc.cube_xy))
            v_pred = va.v_demo_peak * math.sqrt(dist_ct / max(va.dist_demo_ct, 0.05))
            print(f"  CUE IK: grasp={sol_g is not None} aim={sol_a is not None} strike_end={sol_e is not None}")
            print(f"  CUE PLAN: grip={np.round(c.grip_xy,3).tolist()} piv={np.round(c.pivot_xy,3).tolist()} xy_aim={np.round(xy_aim,3).tolist()} v_pred={v_pred:.3f}m/s")
