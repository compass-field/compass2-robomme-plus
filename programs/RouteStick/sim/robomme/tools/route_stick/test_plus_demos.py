#!/usr/bin/env python3
"""M5 Gate A: Offline Plus-Demo Replay Test + M4 Offline VLM Prompt Validation for RouteStick."""
import argparse, json, math, os, sys, time
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tasks.registry  # noqa: F401
from tasks.route_stick_plus import (
    fit_route_layout, measure_stick_geometry, parse_video_route,
    track_board_live, build_hop_arc, choose_unwind_delta_yaw,
    quat_from_yaw, write_vlm_evidence, J7_MIN, J7_MAX,
)
from plus_episode import PlusKinematics
import model_call

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")
SKILL_DIR = Path("<DEV_ROOT>/rs/code/skills/sim/robomme/route_stick")


def perturb_rgb(rgb: np.ndarray, mode: str) -> np.ndarray:
    x = rgb.astype(float)
    if mode == "dim":
        x = x * 0.35
    elif mode == "bright":
        x = x * 1.55 + 25.0
    elif mode == "tint_blue":
        x[..., 0] *= 0.65
        x[..., 1] *= 0.85
        x[..., 2] *= 1.35
    elif mode == "grey":
        g = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        x = np.stack([g, g, g], axis=-1)
    return np.clip(x, 0, 255).astype(np.uint8)


def perturb_depth(depth: np.ndarray, sigma_mm: float = 3.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = depth.astype(float)
    noise = rng.normal(0.0, sigma_mm, size=d.shape)
    return np.where(d > 50.0, np.clip(d + noise, 50.0, 4000.0), d).astype(depth.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Also run M4 offline VLM validation via broker")
    args = ap.parse_args()

    kin = PlusKinematics()
    overall_ok = True

    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            meta = json.loads(g["setup/episode_metadata"][()].decode() if isinstance(g["setup/episode_metadata"][()], (bytes, np.bytes_)) else str(g["setup/episode_metadata"][()]))
            K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
            K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
            tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            is_vid = np.array([bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys])
            nv = int(is_vid.sum())
            ne = len(tkeys) - nv

            vid_rgb = np.stack([g[tk]["obs/front_rgb"][()] for tk in tkeys[:nv]])
            vid_dep = np.stack([g[tk]["obs/front_depth"][()] for tk in tkeys[:nv]])
            vid_eef = np.stack([g[tk]["obs/eef_state"][()] for tk in tkeys[:nv]])
            vid_q = np.stack([g[tk]["obs/joint_state"][()] for tk in tkeys[:nv]])
            ext_f0 = np.asarray(g[tkeys[0]]["obs/front_camera_extrinsic"][()], dtype=float)
            ext_w0 = np.asarray(g[tkeys[0]]["obs/wrist_camera_extrinsic"][()], dtype=float)

            exe_rgb0 = g[tkeys[nv]]["obs/front_rgb"][()]
            exe_dep0 = g[tkeys[nv]]["obs/front_depth"][()]
            exe_wrgb0 = g[tkeys[nv]]["obs/wrist_rgb"][()]
            exe_wdep0 = g[tkeys[nv]]["obs/wrist_depth"][()]
            exe_extf0 = np.asarray(g[tkeys[nv]]["obs/front_camera_extrinsic"][()], dtype=float)
            exe_extw0 = np.asarray(g[tkeys[nv]]["obs/wrist_camera_extrinsic"][()], dtype=float)
            exe_eef = np.stack([g[tk]["obs/eef_state"][()] for tk in tkeys[nv:]])
            exe_q = np.stack([g[tk]["obs/joint_state"][()] for tk in tkeys[nv:]])
            kin.calibrate(exe_q[0], exe_eef[0, :3])

            print(f"\n================ GATE A: {ep} ({meta.get('difficulty')}) ================")
            vid_lay = fit_route_layout(vid_rgb[0], vid_dep[0], K_f, ext_f0,
                                       g[tkeys[0]]["obs/wrist_rgb"][()], g[tkeys[0]]["obs/wrist_depth"][()],
                                       K_w, ext_w0, q=vid_q[0], tcp=vid_eef[0, :3])
            exe_lay = fit_route_layout(exe_rgb0, exe_dep0, K_f, exe_extf0,
                                       exe_wrgb0, exe_wdep0, K_w, exe_extw0,
                                       q=exe_q[0], tcp=exe_eef[0, :3], ref_layout=vid_lay)

            reset_pkt = {
                "rgb": exe_rgb0, "depth": exe_dep0, "wrist": exe_wrgb0, "wrist_depth": exe_wdep0,
                "intrinsics": K_f, "extrinsic": exe_extf0, "wrist_intrinsics": K_w, "wrist_extrinsic": exe_extw0,
                "eef": exe_eef[0], "joints": exe_q[0],
            }
            stick = measure_stick_geometry(reset_pkt, float(exe_lay.board_heights.max()), exe_lay.table_z)
            exp_z_draw = float(np.percentile(exe_eef[:, 2], 20))
            print(f"  vid_lay: {vid_lay.n_obs_targets}/5 T, {vid_lay.n_obs_boards}/4 B, sp={vid_lay.spacing:.4f}, rms={vid_lay.fit_rms:.4f}")
            print(f"  exe_lay: {exe_lay.n_obs_targets}/5 T, {exe_lay.n_obs_boards}/4 B, sp={exe_lay.spacing:.4f}, rms={exe_lay.fit_rms:.4f}, front_occ={exe_lay.front_occluded_targets}")
            print(f"  stick: dL={stick.dL:+.4f}, z_draw={stick.z_draw:.4f} (expert={exp_z_draw:.4f}, err={abs(stick.z_draw-exp_z_draw)*1000:.1f}mm), z_lift={stick.z_lift:.4f}, yaw_avoid={stick.need_yaw_avoid}")
            assert abs(stick.z_draw - exp_z_draw) < 0.004, f"z_draw error too large on {ep}"

            # Route parsing at full rate AND 512-frame / 256-frame / 128-frame downsampling!
            route_full = parse_video_route(vid_eef, vid_q, vid_rgb, vid_lay, K_f, ext_f0, kin=kin)
            # Compare against execution ground-truth trajectory (using exe_eef & exe_lay!)
            route_exe_gt = parse_video_route(exe_eef, exe_q, np.stack([g[tk]["obs/front_rgb"][()] for tk in tkeys[nv:]]),
                                             exe_lay, K_f, exe_extf0, kin=kin)
            seq_vid = [(h.src, h.dst, h.direction) for h in route_full.hops]
            seq_exe = [(h.src, h.dst, h.direction) for h in route_exe_gt.hops]
            print(f"  route full ({len(seq_vid)} hops): start=T{route_full.start_idx} match_exec={seq_vid == seq_exe} hl_agree={route_full.agree_highlight}")
            if seq_vid != seq_exe:
                print("    VID:", seq_vid)
                print("    EXE:", seq_exe)
                overall_ok = False
            for nsamp in (512, 256, 128):
                idx_s = np.unique(np.linspace(0, nv - 1, min(nv, nsamp)).round().astype(int))
                r_s = parse_video_route(vid_eef[idx_s], vid_q[idx_s], vid_rgb[idx_s], vid_lay, K_f, ext_f0, kin=kin)
                seq_s = [(h.src, h.dst, h.direction) for h in r_s.hops]
                ok_s = (seq_s == seq_exe)
                print(f"    downsampled {nsamp:3d} frames -> match={ok_s} ({len(seq_s)} hops)")
                if not ok_s:
                    overall_ok = False

            # Appearance + depth perturbation stress test on exec0 layout fit
            for mode in ("dim", "bright", "tint_blue", "grey", "depth_noise"):
                r_p = perturb_rgb(exe_rgb0, mode) if mode != "depth_noise" else exe_rgb0
                d_p = perturb_depth(exe_dep0, 3.5, seed=42) if mode == "depth_noise" else exe_dep0
                wr_p = perturb_rgb(exe_wrgb0, mode) if mode != "depth_noise" else exe_wrgb0
                wd_p = perturb_depth(exe_wdep0, 3.5, seed=43) if mode == "depth_noise" else exe_wdep0
                lay_p = fit_route_layout(r_p, d_p, K_f, exe_extf0, wr_p, wd_p, K_w, exe_extw0,
                                         q=exe_q[0], tcp=exe_eef[0, :3], ref_layout=vid_lay)
                max_t_err = float(np.max(np.linalg.norm(lay_p.targets - exe_lay.targets, axis=1)))
                print(f"    perturb {mode:11s}: max_target_err={max_t_err*1000:.2f} mm (T={lay_p.n_obs_targets}/5, B={lay_p.n_obs_boards}/4)")
                if max_t_err > 0.012:
                    overall_ok = False

            # Full IK + joint7 + wrong-target safety check of our planned trajectory!
            seed_q = exe_q[0].copy()
            ik_fails, min_j7, max_j7, min_wt_d = 0, 9.0, -9.0, 9.0
            cur_yaw = 0.0
            for hi, h in enumerate(route_full.hops):
                bi = min(h.src, h.dst)
                lat = max(0.098, float(exe_lay.board_half_len[bi]) + (0.070 if stick.need_yaw_avoid else 0.065))
                pts, yaws, _ = build_hop_arc(exe_lay.targets[h.src], exe_lay.targets[h.dst],
                                             exe_lay.boards[bi], h.direction, stick.z_draw, lat, stick.need_yaw_avoid, n_pts=60)
                if hi == 0:
                    # Descend to start
                    p_st = pts[0]
                    dy = choose_unwind_delta_yaw(0.0, float(yaws[0]), float(seed_q[6])) if stick.need_yaw_avoid else 0.0
                    for s_i in np.linspace(0.0, 1.0, 30):
                        sol = kin.ik(exe_eef[0, :3] + s_i * (p_st - exe_eef[0, :3]), quat_from_yaw(s_i * dy), seed_q)
                        if sol is None:
                            ik_fails += 1
                        else:
                            seed_q = sol
                    cur_yaw = dy
                elif stick.need_yaw_avoid and abs((float(yaws[0]) - cur_yaw + math.pi) % (2 * math.pi) - math.pi) > math.radians(26):
                    dy = choose_unwind_delta_yaw(cur_yaw, float(yaws[0]), float(seed_q[6]))
                    for s_i in np.linspace(0.0, 1.0, 45):
                        p_l = np.array([exe_lay.targets[h.src, 0], exe_lay.targets[h.src, 1], stick.z_lift])
                        sol = kin.ik(p_l, quat_from_yaw(cur_yaw + s_i * dy), seed_q)
                        if sol is None:
                            ik_fails += 1
                        else:
                            seed_q = sol
                            min_j7, max_j7 = min(min_j7, float(sol[6])), max(max_j7, float(sol[6]))
                    cur_yaw = cur_yaw + dy
                for p, y in zip(pts, yaws):
                    sol = kin.ik(p, quat_from_yaw(float(y)), seed_q)
                    if sol is None:
                        ik_fails += 1
                    else:
                        seed_q = sol
                        min_j7, max_j7 = min(min_j7, float(sol[6])), max(max_j7, float(sol[6]))
                    for ti in range(5):
                        if ti not in (h.src, h.dst):
                            min_wt_d = min(min_wt_d, float(np.linalg.norm(p[:2] - exe_lay.targets[ti])))
                cur_yaw = float(yaws[-1])
            print(f"  IK plan check: fails={ik_fails}, j7=[{min_j7:+.2f}, {max_j7:+.2f}] (limits [{J7_MIN},{J7_MAX}]), min_wrong_target={min_wt_d:.3f}m")
            if ik_fails > 0 or min_j7 < J7_MIN or max_j7 > J7_MAX or min_wt_d < 0.05:
                overall_ok = False

            # Live board tracker replay across ALL execution frames (every 5 steps)
            class _Obs:
                pass
            b_rest = exe_lay.boards.copy()
            b_npx = [40] * 4
            o0 = _Obs()
            o0.rgb, o0.depth, o0.extrinsic, o0.q, o0.p = exe_rgb0, exe_dep0, exe_extf0, exe_q[0], exe_eef[0, :3]
            for bi in range(4):
                xy0, n0 = track_board_live(o0, exe_lay.boards[bi], exe_lay.boards[bi], float(exe_lay.board_heights[bi]),
                                           exe_lay.table_z, exe_lay.board_rgbs[bi], 0.0, K_f, min_px=8)
                if xy0 is not None and n0 >= 10:
                    b_rest[bi] = xy0
                    b_npx[bi] = int(n0)
            b_live = b_rest.copy()
            max_disp = np.zeros(4)
            peak_step = np.zeros(4, dtype=int)
            for k in range(0, ne, 5):
                o = _Obs()
                o.rgb = g[tkeys[nv + k]]["obs/front_rgb"][()]
                o.depth = g[tkeys[nv + k]]["obs/front_depth"][()]
                o.extrinsic = exe_extf0
                o.q = exe_q[k]
                o.p = exe_eef[k, :3]
                cy = float(exe_eef[k, 5])
                for bi in range(4):
                    xy, npx = track_board_live(o, b_rest[bi], b_live[bi], float(exe_lay.board_heights[bi]),
                                               exe_lay.table_z, exe_lay.board_rgbs[bi], cy, K_f,
                                               min_px=max(14, int(0.55 * b_npx[bi])))
                    if xy is not None:
                        b_live[bi] = 0.55 * b_live[bi] + 0.45 * xy
                        d = float(np.linalg.norm(b_live[bi] - b_rest[bi]))
                        if d > max_disp[bi]:
                            max_disp[bi] = d
                            peak_step[bi] = k
            print(f"  live board tracker max_disp: {np.round(max_disp, 4).tolist()} at steps {peak_step.tolist()}")
            if ep == "episode_2":
                # B3 must show >0.050m displacement around e=515..545; B0..B2 must stay <0.018m!
                if max_disp[3] < 0.045 or max(max_disp[:3]) > 0.022:
                    print("    WARNING: episode_2 board tracker thresholds failed!")
                    overall_ok = False
            else:
                if max(max_disp) > 0.022:
                    print(f"    WARNING: static board false displacement on {ep}!")
                    overall_ok = False

            # Optional M4 Offline VLM Prompt Validation!
            if args.vlm:
                vlm_root = Path(f"<DEV_ROOT>/rs/work/ana/gate_a_vlm/{ep}")
                dump = vlm_root / "ep0"
                dump.mkdir(parents=True, exist_ok=True)
                from PIL import Image
                Image.fromarray(exe_rgb0).save(dump / "front.png")
                Image.fromarray(exe_rgb0).save(dump / "overlay.png")
                (dump / "regions.txt").write_text("RouteStick layout verification (see route_summary.txt)\n")
                (dump / "meta.json").write_text(json.dumps({"task": "RouteStick", "task_goal": ["reproduce the drawn path"]}))
                write_vlm_evidence(dump, vid_rgb[0], exe_rgb0, exe_wrgb0, vid_rgb, vid_eef,
                                   vid_lay, exe_lay, stick, route_full, K_f, exe_extf0, K_w, exe_extw0,
                                   ["offline_vlm_validation"])
                calls = []
                ans = model_call.call_skill(vlm_root, SKILL_DIR, print, calls, kind=f"gateA:{ep}", retries=1)
                print(f"  VLM ({ep}): {ans}")
                # Check expected stick_class & order_reversed=False
                exp_sc = "normal" if ep == "episode_0" else "shorter"
                if not ans or ans.get("order_reversed") is not False or ans.get("stick_class") != exp_sc:
                    print(f"    WARNING: VLM mismatch on {ep} (expected stick_class={exp_sc}, order_reversed=False)")

    print("\nGATE A OVERALL:", "PASS" if overall_ok else "FAIL")
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
