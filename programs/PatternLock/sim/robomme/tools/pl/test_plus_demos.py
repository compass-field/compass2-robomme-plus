#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay Test for PatternLock (free, 0 starts).
Tests grid detection, pattern decoding (native & 512-frame downsampled), synthetic perturbations,
3D stick cylinder calibration, full StickKinematics IK reachability, and optional live VLM validation."""
import argparse, json, os, re, sys, tempfile, time
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "<DEV_ROOT>/pl/code/sim/robomme")
from plus_episode import PlusKinematics
from tasks import registry  # noqa: F401
from tasks import pl_plus as pl
from field import Stage, Workspace, correction_path

H5_PATH = Path("<DEV_ROOT>/pl/demos/h5/record_dataset_PatternLock.h5")

def read_str(v):
    if isinstance(v, bytes): return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray): return read_str(v.reshape(-1)[0])
    return str(v)

def gt_pattern_from_subgoals(ep, t_keys, idxs):
    seq = []
    prev = None
    for idx in idxs:
        sg = read_str(ep[t_keys[idx]]["info"]["simple_subgoal"][()])
        if sg != prev:
            ms = [(int(a), int(b)) for a, b in re.findall(r"\((\d+),\s*(\d+)\)", sg)]
            for rc in ms:
                if not seq or seq[-1] != rc:
                    seq.append(rc)
            prev = sg
    return seq

def perturb_rgb(rgb_seq, mode):
    a = rgb_seq.astype(np.float32)
    if mode == "dim":
        return np.clip(a * 0.35, 0, 255).astype(np.uint8)
    if mode == "warm":
        a[..., 0] *= 1.25; a[..., 1] *= 0.95; a[..., 2] *= 0.65
        return np.clip(a, 0, 255).astype(np.uint8)
    if mode == "blue":
        a[..., 0] *= 0.60; a[..., 1] *= 0.90; a[..., 2] *= 1.35
        return np.clip(a, 0, 255).astype(np.uint8)
    if mode == "grey":
        g = a.mean(axis=-1, keepdims=True)
        return np.repeat(np.clip(g, 0, 255).astype(np.uint8), 3, axis=-1)
    return rgb_seq

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Run live high-effort VLM validation via broker")
    args = ap.parse_args()

    base_kin = PlusKinematics()
    failures = []

    with h5py.File(H5_PATH, "r") as f:
        for ep_name in sorted(f.keys()):
            ep = f[ep_name]
            meta = json.loads(read_str(ep["setup"]["episode_metadata"][()]))
            K_f = np.asarray(ep["setup"]["front_camera_intrinsic"][()], dtype=float)
            K_w = np.asarray(ep["setup"]["wrist_camera_intrinsic"][()], dtype=float)
            t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            is_demo = np.array([bool(ep[tk]["info"]["is_video_demo"][()]) for tk in t_keys])
            demo_idx = np.where(is_demo)[0]
            exec_idx = np.where(~is_demo)[0]
            gt_seq = gt_pattern_from_subgoals(ep, t_keys, demo_idx)

            print(f"\n==================== {ep_name} ({meta['difficulty']}) GT len={len(gt_seq)} ====================")
            print(f"  GT pattern: {gt_seq}")

            # Load DEMO arrays
            rgb_d = np.stack([np.asarray(ep[t_keys[i]]["obs"]["front_rgb"][()], dtype=np.uint8) for i in demo_idx])
            dep_d = np.stack([np.asarray(ep[t_keys[i]]["obs"]["front_depth"][()], dtype=np.float64).squeeze() for i in demo_idx])
            eef_d = np.stack([np.asarray(ep[t_keys[i]]["obs"]["eef_state"][()], dtype=float)[:6] for i in demo_idx])
            ext_f = np.asarray(ep[t_keys[demo_idx[0]]]["obs"]["front_camera_extrinsic"][()], dtype=float)

            # 1. Grid detection (DEMO multi-frame + EXEC reset frame)
            s_idx = np.unique(np.linspace(0, len(demo_idx) - 1, 8).round().astype(int))
            gD = pl.fit_grid_from_depths([dep_d[i] for i in s_idx], K_f, ext_f)
            obs_e0 = ep[t_keys[exec_idx[0]]]["obs"]
            dep_e0 = np.asarray(obs_e0["front_depth"][()], dtype=np.float64).squeeze()
            ext_e0 = np.asarray(obs_e0["front_camera_extrinsic"][()], dtype=float)
            gE = pl.fit_grid_from_depths([dep_e0], K_f, ext_e0, expected_shape=(gD.rows, gD.cols))
            ok_d, rd = pl.grid_evidence_check(gD, "demo")
            ok_e, re_ = pl.grid_evidence_check(gE, "exec")
            print(f"  Grid DEMO: {gD.rows}x{gD.cols} inl={gD.n_inliers} err={gD.fit_err_mm:.2f}mm ok={ok_d} | "
                  f"EXEC: {gE.rows}x{gE.cols} inl={gE.n_inliers} err={gE.fit_err_mm:.2f}mm sp_ratio={gE.spacing/gD.spacing:.3f} ang={gE.angle_deg:.2f}deg ok={ok_e}")
            if not (ok_d and ok_e and gD.rows == 5 and gE.rows == 5):
                failures.append(f"{ep_name}: grid fail {rd} {re_}")

            # 2. Pattern decode: native AND 512-frame uniformly downsampled!
            for tag, keep_idx in [
                ("native", np.arange(len(demo_idx))),
                ("512_sampled", np.unique(np.linspace(0, len(demo_idx) - 1, min(512, len(demo_idx))).round().astype(int))),
            ]:
                seq, info = pl.decode_demo_pattern(None, rgb_d[keep_idx], eef_d[keep_idx], keep_idx, gD, gE, log=lambda m: None)
                ok = (seq == gt_seq)
                print(f"  Decode [{tag:11s}] ({len(keep_idx):3d}f): match={ok} route={info['route']} vlm_triggers={info['vlm_reasons']}")
                if not ok:
                    print(f"    GOT: {seq}")
                    failures.append(f"{ep_name} {tag}: got {seq} != {gt_seq}")

            # 3. Synthetic perturbations on demo RGB & depth (VLM off -> mechanical resilience!)
            rng = np.random.default_rng(42)
            for pmode in ("dim", "warm", "blue", "grey"):
                seq_p, info_p = pl.decode_demo_pattern(None, perturb_rgb(rgb_d, pmode), eef_d, np.arange(len(demo_idx)), gD, gE, log=lambda m: None)
                ok = (seq_p == gt_seq)
                print(f"  Perturb [{pmode:5s}]: match={ok} red_len={len(info_p['seq_red'])} kin_len={len(info_p['seq_kin'])} vlm_triggers={info_p['vlm_reasons']}")
                if not ok:
                    failures.append(f"{ep_name} perturb {pmode}: got {seq_p}")
            # Depth noise 3mm on EXEC grid!
            dep_noisy = np.clip(dep_e0 + rng.normal(0, 3.0, dep_e0.shape), 0, 10000)
            gE_n = pl.fit_grid_from_depths([dep_noisy], K_f, ext_e0, expected_shape=(gD.rows, gD.cols))
            max_node_shift = max(float(np.linalg.norm(gE_n.nodes_xy[k] - gE.nodes_xy[k])) for k in gE.nodes_xy) * 1000.0
            print(f"  Perturb [depth_noise 3mm]: inl={gE_n.n_inliers}/25 max_node_shift={max_node_shift:.2f}mm")
            if max_node_shift > 5.0:
                failures.append(f"{ep_name} depth_noise shift {max_node_shift:.2f}mm")

            # 4. Stick calibration (wrist_t0 + front_depth refinement) & StickKinematics IK reachability!
            q0 = np.asarray(obs_e0["joint_state"][()], dtype=float)
            eef0 = np.asarray(obs_e0["eef_state"][()], dtype=float)[:3]
            kin = pl.StickKinematics(base_kin, q0, eef0)
            p_h0, R_h0 = kin.hand_origin_and_R(q0)
            w_pts, w_clip = pl._extract_wrist_stick_pts(
                np.asarray(obs_e0["wrist_depth"][()], dtype=np.float64).squeeze(),
                K_w, np.asarray(obs_e0["wrist_camera_extrinsic"][()], dtype=float), p_h0, R_h0
            )
            calib = pl.fit_stick_cylinder(w_pts, length_clipped=w_clip, source="wrist_t0", fixed_r=None)
            # Compare against GT from exec_idx[100]
            obsm = ep[t_keys[exec_idx[min(100, len(exec_idx) - 1)]]]["obs"]
            qm_gt = np.asarray(obsm["eef_state_raw"]["quat"][()], dtype=float)
            Rm_gt = pl.quat_wxyz_to_R(qm_gt)
            u_gt = Rm_gt.T @ np.array([0.0, 0.0, -1.0])
            eefm = np.asarray(obsm["eef_state"][()], dtype=float)[:3]
            p_hm, _ = kin.hand_origin_and_R(np.asarray(obsm["joint_state"][()], dtype=float))
            L_gt = (p_hm + Rm_gt @ pl.STICK_BASE_H)[2] - 0.070
            err_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(calib.u_stick_h, u_gt), -1.0, 1.0))))
            # Simulate front_depth refinement if clipped
            if calib.length_clipped:
                pf = pl._extract_front_stick_pts(
                    np.asarray(obsm["front_depth"][()], dtype=np.float64).squeeze(),
                    K_f, np.asarray(obsm["front_camera_extrinsic"][()], dtype=float), p_hm, Rm_gt, gE.table_z
                )
                rel = pf - pl.STICK_BASE_H[None, :]
                s = rel @ calib.u_stick_h
                perp = np.linalg.norm(rel - s[:, None] * calib.u_stick_h[None, :], axis=1)
                inl = (np.abs(perp - calib.radius) < 0.005) & (s > 0.005)
                if inl.sum() >= 15:
                    calib.length = float(np.percentile(s[inl], 99))
            dL_mm = (calib.length - L_gt) * 1000.0
            print(f"  Stick calib: err={err_deg:.2f}deg L={calib.length:.4f}m (dL={dL_mm:+.1f}mm) rms={calib.rms_mm}mm inl={calib.n_inliers} conf={calib.confident}")
            if err_deg > 2.5 or abs(dL_mm) > 8.0 or not calib.confident:
                failures.append(f"{ep_name} stick calib err={err_deg:.2f}deg dL={dL_mm:.1f}mm")

            # 5. Full IK simulation across ENTIRE EXEC path (home -> align_high -> descend_0 -> all nodes!)
            R_draw = pl.target_draw_R(calib.u_stick_h)
            q_draw = pl.R_to_quat_wxyz(R_draw)
            kin.set_stick_axis(calib.u_stick_h, allow_yaw_fallback=True)
            seed = q0.copy()
            cur_p = eef0.copy()
            cur_q_wxyz = kin.fk_pose(seed)[1]
            ik_fails = 0
            max_dq = 0.0
            total_steps = 0
            # Waypoint targets: align_high -> descend_0 -> node 1..K-1
            wps = [
                ("align_high", calib.eef_for_tip_world(np.array([*gE.nodes_xy[gt_seq[0]], pl.SAFE_HIGH_TIP_Z]), R_draw), 0.013),
                ("descend_0", calib.eef_for_tip_world(np.array([*gE.nodes_xy[gt_seq[0]], pl.DRAW_TIP_Z]), R_draw), 0.008),
            ]
            for rc in gt_seq[1:]:
                wps.append((f"node_{rc}", calib.eef_for_tip_world(np.array([*gE.nodes_xy[rc], pl.DRAW_TIP_Z]), R_draw), 0.0055))
            from runtime import slerp_limited, ROT_STEP
            for name, goal, mstep in wps:
                z_min = calib.min_safe_eef_z(R_draw, gE.table_z)
                goal = goal.copy(); goal[2] = max(goal[2], z_min)
                st = Stage(name, goal, [0.004, 0.004, 0.004], Workspace(goal, 0.0, -1.0), [], floor_z=0.01)
                for _ in range(200):
                    if np.linalg.norm(cur_p - goal) < 0.004:
                        break
                    pts, _ = correction_path(st, cur_p, 1, max_step=mstep, budget=mstep)
                    nxt_p = pts[0]
                    cur_q_wxyz = slerp_limited(cur_q_wxyz, q_draw, ROT_STEP)
                    sol = kin.ik(nxt_p, cur_q_wxyz, seed)
                    if sol is None:
                        ik_fails += 1
                    else:
                        max_dq = max(max_dq, float(np.max(np.abs(sol - seed))))
                        seed = sol
                        cur_p = kin.fk(seed)
                    total_steps += 1
            step_lim = int(np.ceil(1.5 * meta["oracle_policy_step"])) + 200
            margin_pct = 100.0 * (step_lim - total_steps) / step_lim
            print(f"  Full IK path replay: steps={total_steps}/{step_lim} (spare={margin_pct:.1f}%), ik_fails={ik_fails}, max_dq={max_dq:.3f}rad")
            if ik_fails > 0 or total_steps >= step_lim:
                failures.append(f"{ep_name} IK fail={ik_fails} steps={total_steps}/{step_lim}")

            # 6. Optional live VLM validation on ep1, ep2 (512-sampled), and grey-perturbed ep2!
            if args.vlm and ep_name in ("episode_1", "episode_2"):
                import model_call
                sk = Path("<DEV_ROOT>/pl/code/skills/sim/robomme/pl")
                cases = [(f"{ep_name}_clean_512", rgb_d[np.unique(np.linspace(0, len(demo_idx)-1, min(512, len(demo_idx))).round().astype(int))])]
                if ep_name == "episode_2":
                    cases.append((f"{ep_name}_grey_no_red", perturb_rgb(rgb_d[np.unique(np.linspace(0, len(demo_idx)-1, 512).round().astype(int))], "grey")))
                for cname, rgb_c in cases:
                    with tempfile.TemporaryDirectory(prefix="pl_vlm_") as td:
                        d = Path(td) / "ep0"
                        d.mkdir(parents=True)
                        # Write minimal dump files expected by compile_codex
                        from PIL import Image
                        Image.fromarray(np.asarray(obs_e0["front_rgb"][()], dtype=np.uint8)).save(d / "front.png")
                        Image.fromarray(np.asarray(obs_e0["front_rgb"][()], dtype=np.uint8)).save(d / "overlay.png")
                        (d / "regions.txt").write_text(f"Grid {gE.rows}x{gE.cols}\n")
                        (d / "meta.json").write_text(json.dumps({"task_goal": ["Watch the video carefully, then use the drawing stick attached to the robot to reproduce the same pattern"]}))
                        keep_i = np.unique(np.linspace(0, len(demo_idx)-1, len(rgb_c)).round().astype(int))
                        re_ev, _ = pl._extract_red_sequence(rgb_c, gD)
                        kv, kp, _ = pl._extract_kinematic_sequence(eef_d[keep_i], keep_i, gD)
                        pl._render_vlm_evidence(d, rgb_c, gD, re_ev, kv, kp, extra_note=cname)
                        os.environ["COMPASS_LLM_BROKER"] = "http://127.0.0.1:8770"
                        os.environ["COMPASS_LLM_BROKER_INLINE"] = "1"
                        os.environ["COMPILE_MODEL"] = "gpt-6.1-sol"
                        os.environ["COMPILE_EFFORT"] = "high"
                        os.environ["COMPILE_TIMEOUT"] = "110"
                        calls = []
                        t_v = time.time()
                        ans = model_call.call_skill(Path(td), sk, print, calls, kind=f"vlm_test:{cname}", retries=1, max_calls=3)
                        dt_v = time.time() - t_v
                        vseq = [(int(p["row"]), int(p["col"])) for p in ans["pattern"]] if ans and "pattern" in ans else []
                        ok_v = (vseq == gt_seq)
                        print(f"  LIVE VLM [{cname}] ({dt_v:.1f}s, conf={ans.get('confident') if ans else None}): match={ok_v} seq={vseq}")
                        if not ok_v:
                            failures.append(f"VLM {cname}: got {vseq} != {gt_seq}")

    print("\n=== GATE A SUMMARY ===")
    if failures:
        print("FAILURES:", failures)
        sys.exit(1)
    print("ALL GATE A CHECKS PASSED (0 failures, 0 exceptions)!")

if __name__ == "__main__":
    main()
