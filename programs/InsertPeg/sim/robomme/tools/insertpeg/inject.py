"""Adversarial multi-factor scene & sensor injector for original RoboMME InsertPeg (Gate B offline test harness only).

Never imported by method runtime code; invoked exclusively by tools/fake_plus/fake_plus_sim.py via SPEC.injector.
"""
from __future__ import annotations

import numpy as np
import sapien
import torch
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry.rotation_conversions import euler_angles_to_matrix, matrix_to_quaternion
from robomme.robomme_env.utils.object_generation import build_peg


def _build_custom_box(u, inner_radius: float, outer_radius: float, depth: float, center=(0.0, 0.0), name="box_with_hole_inj"):
    builder = u.scene.create_actor_builder()
    thickness = (outer_radius - inner_radius) * 0.5
    half_center = [float(x) * 0.5 for x in center]
    half_sizes = [
        [depth, max(0.002, thickness - half_center[0]), outer_radius],
        [depth, max(0.002, thickness + half_center[0]), outer_radius],
        [depth, outer_radius, max(0.002, thickness - half_center[1])],
        [depth, outer_radius, max(0.002, thickness + half_center[1])],
    ]
    offset = thickness + inner_radius
    poses = [
        sapien.Pose([0.0, offset + half_center[0], 0.0]),
        sapien.Pose([0.0, -offset + half_center[0], 0.0]),
        sapien.Pose([0.0, 0.0, offset + half_center[1]]),
        sapien.Pose([0.0, 0.0, -offset + half_center[1]]),
    ]
    mat = sapien.render.RenderMaterial(base_color=sapien_utils.hex2rgba("#FFD289"), roughness=0.5, specular=0.5)
    for hs, ps in zip(half_sizes, poses):
        builder.add_box_collision(ps, hs)
        builder.add_box_visual(ps, hs, material=mat)
    return builder.build_kinematic(name)


class InsertPegInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("rng_seed", 12345)) + int(getattr(self.u, "seed", 0)))
        self.step_k = 0
        self.record = {"spec": dict(self.spec), "applied": []}
        self._apply_reset_injections()

    def _apply_reset_injections(self):
        u = self.u
        # 1. Tight / off-center / shifted hole box replacement
        hole_w = self.spec.get("hole_width_m")
        hole_ctr = self.spec.get("hole_center")
        box_shift = self.spec.get("box_shift_xy")
        box_dyaw_deg = float(self.spec.get("box_dyaw_deg", 0.0))

        old_box = u.box
        p_raw = old_box.pose.p
        q_raw = old_box.pose.q
        p_box = np.asarray(p_raw.detach().cpu().numpy() if hasattr(p_raw, "detach") else p_raw, dtype=float).ravel()[:3]
        q_box = np.asarray(q_raw.detach().cpu().numpy() if hasattr(q_raw, "detach") else q_raw, dtype=float).ravel()[:4]

        if box_shift is not None:
            p_box[0] += float(box_shift[0])
            p_box[1] += float(box_shift[1])
        if abs(box_dyaw_deg) > 1e-4:
            from scipy.spatial.transform import Rotation as R
            R_old = R.from_quat([q_box[1], q_box[2], q_box[3], q_box[0]])
            R_new = R.from_euler("z", np.deg2rad(box_dyaw_deg)) * R_old
            qn = R_new.as_quat()  # xyzw
            q_box = np.array([qn[3], qn[0], qn[1], qn[2]], dtype=float)

        if hole_w is not None or hole_ctr is not None:
            inner_r = float(hole_w) * 0.5 if hole_w is not None else float(u.radius) * 1.7
            outer_r = float(u.radius) * 4.0
            depth = float(u.length)
            ctr = tuple(float(c) for c in (hole_ctr or (0.0, 0.0)))
            new_box = _build_custom_box(u, inner_radius=inner_r, outer_radius=outer_r, depth=depth, center=ctr)
            old_box.set_pose(sapien.Pose(p=[5.0, 5.0, -5.0], q=[1.0, 0.0, 0.0, 0.0]))
            new_box.set_pose(sapien.Pose(p=p_box.tolist(), q=q_box.tolist()))
            u.box = new_box
            self.record["applied"].append(f"custom_box(hole_w={2*inner_r*1000:.1f}mm,ctr={ctr})")
        elif box_shift is not None or abs(box_dyaw_deg) > 1e-4:
            old_box.set_pose(sapien.Pose(p=p_box.tolist(), q=q_box.tolist()))
            self.record["applied"].append(f"box_moved(shift={box_shift},dyaw={box_dyaw_deg})")

        # 2. Optional target peg shift/rotation after reset
        peg_shift = self.spec.get("peg_shift_xy")
        peg_dyaw_deg = float(self.spec.get("peg_dyaw_deg", 0.0))
        if peg_shift is not None or abs(peg_dyaw_deg) > 1e-4:
            p_raw = u.peg.pose.p
            q_raw = u.peg.pose.q
            pp = np.asarray(p_raw.detach().cpu().numpy() if hasattr(p_raw, "detach") else p_raw, dtype=float).ravel()[:3]
            qq = np.asarray(q_raw.detach().cpu().numpy() if hasattr(q_raw, "detach") else q_raw, dtype=float).ravel()[:4]
            if peg_shift is not None:
                pp[0] += float(peg_shift[0])
                pp[1] += float(peg_shift[1])
            if abs(peg_dyaw_deg) > 1e-4:
                from scipy.spatial.transform import Rotation as R
                R_old = R.from_quat([qq[1], qq[2], qq[3], qq[0]])
                R_new = R.from_euler("z", np.deg2rad(peg_dyaw_deg)) * R_old
                qn = R_new.as_quat()
                qq = np.array([qn[3], qn[0], qn[1], qn[2]], dtype=float)
            u.peg.set_pose(sapien.Pose(p=pp.tolist(), q=qq.tolist()))
            self.record["applied"].append(f"peg_moved(shift={peg_shift},dyaw={peg_dyaw_deg})")

        # 3. Optional extra distractor pegs (reproduce 4-peg / 5-peg clutter!)
        n_extra = int(self.spec.get("extra_pegs", 0))
        if n_extra > 0:
            existing_xy = [p_box[:2]]
            for pg_obj in u.pegs:
                pr = pg_obj.pose.p
                existing_xy.append(np.asarray(pr.detach().cpu().numpy() if hasattr(pr, "detach") else pr, dtype=float).ravel()[:2])
            for k in range(n_extra):
                placed = False
                for _ in range(200):
                    xy = np.array([self.rng.uniform(-0.28, -0.04), self.rng.uniform(-0.28, 0.28)])
                    if all(np.linalg.norm(xy - ex) > 0.095 for ex in existing_xy):
                        yaw = float(self.rng.uniform(-np.pi * 0.4, np.pi * 0.4))
                        ym = euler_angles_to_matrix(torch.tensor([[0.0, 0.0, yaw]], dtype=torch.float32), convention="XYZ")
                        yq = matrix_to_quaternion(ym)[0].detach().cpu().numpy().tolist()
                        pose = sapien.Pose(p=[float(xy[0]), float(xy[1]), float(u.radius)], q=yq)
                        try:
                            new_p, nh, nt = build_peg(
                                u, length=float(u.length), radius=float(u.radius),
                                initial_pose=pose, name=f"peg_extra_inj_{k}",
                                head_color="#3B73B9", tail_color="#C48C46",
                            )
                            new_p.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), 0.0], q=yq))
                            u.pegs.append(new_p)
                            u.peg_heads.append(nh)
                            u.peg_tails.append(nt)
                            existing_xy.append(xy)
                            placed = True
                        except Exception as exc:
                            self.log(f"inject extra_peg skipped: {exc!r}")
                        break
                if placed:
                    self.record["applied"].append(f"extra_peg_{k}")

        # Step physics 1 settle sub-tick without advancing env step counter? No, Kinematic box needs scene update via render
        try:
            u.scene.update_render()
        except Exception:
            pass

    def before_step(self, k: int):
        self.step_k = k

    def _apply_rgb_fx(self, img: np.ndarray, is_video_frame: bool) -> np.ndarray:
        x = img.astype(np.float32)
        if self.spec.get("light_overexposure"):
            H, W = x.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            # Spotlights shift between video and execution (matching Plus ep0!)
            c1 = (0.35 * W, 0.55 * H) if is_video_frame else (0.58 * W, 0.48 * H)
            c2 = (0.72 * W, 0.65 * H) if is_video_frame else (0.28 * W, 0.62 * H)
            s1 = np.exp(-((xx - c1[0]) ** 2 + (yy - c1[1]) ** 2) / (58.0 ** 2))
            s2 = np.exp(-((xx - c2[0]) ** 2 + (yy - c2[1]) ** 2) / (52.0 ** 2))
            x = x * 0.85 + 210.0 * (s1 + 0.85 * s2)[..., None]
        if self.spec.get("dim"):
            x = x * float(self.spec["dim"])
        if self.spec.get("tint"):
            t = np.asarray(self.spec["tint"], dtype=np.float32).reshape(1, 1, 3)
            x = x * t
        return np.clip(x, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        out = dict(obs)
        is_vid = (self.step_k == 0 and self.spec.get("_in_reset_hist", False))
        if self.spec.get("light_overexposure") or self.spec.get("dim") or self.spec.get("tint"):
            for k in ("front_rgb", "wrist_rgb"):
                if k in out and out[k] is not None:
                    out[k] = self._apply_rgb_fx(out[k], is_video_frame=(self.step_k == 0))
        dnoise = float(self.spec.get("depth_noise_mm", 0.0))
        if dnoise > 0:
            for k in ("front_depth", "wrist_depth"):
                if k in out and out[k] is not None:
                    d = out[k].astype(np.float32)
                    mask = d > 10.0
                    d[mask] += self.rng.normal(0.0, dnoise, size=int(mask.sum())).astype(np.float32)
                    out[k] = np.clip(d, 0, 10000).astype(out[k].dtype)
        # Optional: corrupt video EEF on frames() calls (while step_k == 0) to test VLM rescue of blind kinematics!
        if self.spec.get("degrade_video_eef") and self.step_k == 0:
            if "eef_state" in out and out["eef_state"] is not None:
                e = out["eef_state"].astype(float).copy()
                # Only corrupt when gripper is low / closed (grasp & insert frames), NOT reset frame (z > 0.45)
                if e[2] < 0.40:
                    e[:2] += np.array([0.14, -0.14])
                    out["eef_state"] = e
        return out


def make(env, spec: dict, log=print):
    return InsertPegInjector(env, spec, log=log)
