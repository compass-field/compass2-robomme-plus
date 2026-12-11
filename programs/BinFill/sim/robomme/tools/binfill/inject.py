"""Scene-change & appearance injector for ORIGINAL RoboMME BinFill (offline stress harness only).

The injector may read and set ORIGINAL simulator state (it is the test harness, never the method).
All mutations keep the original BinFill evaluator consistent with the injected scene.
"""
from __future__ import annotations

import numpy as np
import sapien
import torch


def _pos3(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _quat4(actor) -> np.ndarray:
    q = actor.pose.q
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


class BinFillInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.record = {"spec": self.spec, "events": []}
        self._step = 0
        self._saved_poses = {}
        self._swapped_once = False
        self._shifted = False
        self._belt_y_min = float(self.spec.get("y_min", -0.25))
        self._belt_y_max = float(self.spec.get("y_max", 0.25))

        # Apply step-0 mutations (late_spawn hiding or initial bin shift)
        if self.spec.get("late_spawn"):
            self._hide_for_late_spawn()
        if self.spec.get("shift_bin") and int(self.spec.get("shift_step", 0)) == 0:
            self._apply_shift_bin(0)

    def _hide_for_late_spawn(self):
        with torch.no_grad():
            for idx, cube in enumerate(self.u.all_cubes):
                p = _pos3(cube)
                q = _quat4(cube)
                if p[0] < 5.0:
                    self._saved_poses[idx] = (p.copy(), q.copy())
                    cube.set_pose(sapien.Pose(p=[8.0 + idx * 0.2, 8.0, 0.05], q=q.tolist()))
        self.record["events"].append({"step": 0, "event": f"late_spawn_hid_{len(self._saved_poses)}"})

    def _apply_shift_bin(self, k: int):
        if self._shifted:
            return
        self._shifted = True
        btn_xy = _pos3(self.u.button)[:2]
        bin_p = _pos3(self.u.board_with_hole)
        bin_q = _quat4(self.u.board_with_hole)
        # Pick a clear target position for the bin at least 14 cm from button and cubes
        cand = self.spec.get("bin_xy")
        if cand is not None:
            new_xy = np.asarray(cand, dtype=float)
        else:
            # Flip y side of the table
            ny = -0.17 if bin_p[1] >= 0 else 0.17
            nx = 0.08 if abs(btn_xy[0] - 0.08) > 0.14 else -0.02
            new_xy = np.array([nx, ny], dtype=float)
            if np.linalg.norm(new_xy - btn_xy) < 0.14:
                new_xy[0] = 0.12
        # Push any cube that would collide with new bin location away slightly
        with torch.no_grad():
            for c in self.u.all_cubes:
                cp = _pos3(c)
                if cp[0] < 5.0 and np.linalg.norm(cp[:2] - new_xy) < 0.10:
                    d = cp[:2] - new_xy
                    d = d / max(np.linalg.norm(d), 1e-4)
                    np_xy = np.clip(new_xy + d * 0.12, [-0.24, -0.24], [0.16, 0.24])
                    c.set_pose(sapien.Pose(p=[float(np_xy[0]), float(np_xy[1]), float(cp[2])], q=_quat4(c).tolist()))
            self.u.board_with_hole.set_pose(sapien.Pose(p=[float(new_xy[0]), float(new_xy[1]), float(bin_p[2])], q=bin_q.tolist()))
        self.record["events"].append({"step": k, "event": "shift_bin", "new_xy": np.round(new_xy, 3).tolist()})

    def before_step(self, k: int):
        self._step = k
        # 1. Late spawn release
        if self.spec.get("late_spawn") and self._saved_poses:
            t_rel = int(self.spec.get("spawn_step", 100))
            if k >= t_rel:
                with torch.no_grad():
                    for idx, (p, q) in list(self._saved_poses.items()):
                        self.u.all_cubes[idx].set_pose(sapien.Pose(p=[float(p[0]), float(p[1]), float(p[2] + 0.01)], q=q.tolist()))
                self._saved_poses.clear()
                self.record["events"].append({"step": k, "event": "late_spawn_released"})

        # 2. Mid-episode bin shift
        if self.spec.get("shift_bin") and not self._shifted and k >= int(self.spec.get("shift_step", 70)):
            self._apply_shift_bin(k)

        # 3. Conveyor belt motion: move ungrasped cubes on the table at (vx, vy) m/step
        vy = float(self.spec.get("conveyor_vy", 0.0))
        vx = float(self.spec.get("conveyor_vx", 0.0))
        if abs(vy) > 1e-6 or abs(vx) > 1e-6:
            bin_xy = _pos3(self.u.board_with_hole)[:2]
            btn_xy = _pos3(self.u.button)[:2]
            tcp_p = _pos3(self.u.agent.tcp)
            with torch.no_grad():
                for cube in self.u.all_cubes:
                    p = _pos3(cube)
                    if p[0] > 5.0 or p[2] > 0.045:
                        continue  # deleted or lifted
                    if bool(self.u.agent.is_grasping(cube)):
                        continue
                    # Don't move a cube that is falling into the bin
                    if np.linalg.norm(p[:2] - bin_xy) < 0.075:
                        continue
                    nx, ny = p[0] + vx, p[1] + vy
                    if ny > self._belt_y_max:
                        ny = self._belt_y_min
                    elif ny < self._belt_y_min:
                        ny = self._belt_y_max
                    if nx > 0.16:
                        nx = -0.22
                    elif nx < -0.24:
                        nx = 0.14
                    # Strictly keep conveyor lane clear of bin (0.12m) and button (0.10m) so harness never drops cubes in bin
                    if np.linalg.norm(np.array([nx, ny]) - bin_xy) < 0.12:
                        if abs(nx - bin_xy[0]) < 0.11:
                            ny = bin_xy[1] + (0.13 if vy >= 0 else -0.13)
                            if ny > self._belt_y_max: ny = self._belt_y_min
                            elif ny < self._belt_y_min: ny = self._belt_y_max
                    if np.linalg.norm(np.array([nx, ny]) - btn_xy) < 0.10:
                        if abs(nx - btn_xy[0]) < 0.095:
                            ny = btn_xy[1] + (0.11 if vy >= 0 else -0.11)
                            if ny > self._belt_y_max: ny = self._belt_y_min
                            elif ny < self._belt_y_min: ny = self._belt_y_max
                    cube.set_pose(sapien.Pose(p=[float(nx), float(ny), float(p[2])], q=_quat4(cube).tolist()))

        # 4. Wrong-cube swap while gripper descends (tests wrist colour check + discard_wrong!)
        if self.spec.get("swap_wrong") and not self._swapped_once and k >= 15:
            tcp_p = _pos3(self.u.agent.tcp)
            if tcp_p[2] < 0.085:
                # Find closest needed-colour cube and a wrong-colour cube on the table
                need_lists = []
                wrong_lists = []
                if self.u.red_cubes_target_number > 0:
                    need_lists.extend(self.u.red_cubes)
                else:
                    wrong_lists.extend(self.u.red_cubes)
                if self.u.blue_cubes_target_number > 0:
                    need_lists.extend(self.u.blue_cubes)
                else:
                    wrong_lists.extend(self.u.blue_cubes)
                if self.u.green_cubes_target_number > 0:
                    need_lists.extend(self.u.green_cubes)
                else:
                    wrong_lists.extend(self.u.green_cubes)
                near_need = [c for c in need_lists if _pos3(c)[0] < 5.0 and np.linalg.norm(_pos3(c)[:2] - tcp_p[:2]) < 0.045]
                avail_wrong = [c for c in wrong_lists if _pos3(c)[0] < 5.0 and _pos3(c)[2] < 0.045]
                if near_need and avail_wrong:
                    cn, cw = near_need[0], avail_wrong[0]
                    pn, qn = _pos3(cn), _quat4(cn)
                    pw, qw = _pos3(cw), _quat4(cw)
                    with torch.no_grad():
                        cn.set_pose(sapien.Pose(p=pw.tolist(), q=qn.tolist()))
                        cw.set_pose(sapien.Pose(p=pn.tolist(), q=qw.tolist()))
                    self._swapped_once = True
                    self.record["events"].append({"step": k, "event": "swapped_wrong_under_gripper"})

    def patch(self, obs: dict) -> dict:
        out = dict(obs)
        light = self.spec.get("light")
        if light:
            for key in ("front_rgb", "wrist_rgb"):
                if key not in out or out[key] is None:
                    continue
                im = out[key].astype(np.float32)
                if light == "dim":
                    im = im * 0.35
                elif light == "very_dim":
                    im = im * 0.22
                elif light == "tint_warm":
                    im = im * np.array([1.22, 0.92, 0.58], dtype=np.float32)
                elif light == "tint_blue":
                    im = im * np.array([0.62, 0.90, 1.32], dtype=np.float32)
                elif light == "low_contrast":
                    im = 128.0 + (im - 128.0) * 0.55
                out[key] = np.clip(im, 0, 255).astype(np.uint8)

        # Synthetic grey conveyor stripes painted on table pixels (tests policy visual shift)
        if self.spec.get("paint_belt") and "front_rgb" in out and "front_depth" in out:
            rgb = out["front_rgb"].copy()
            # Paint horizontal belt band across middle of front image where table is brown
            band = rgb[95:185, 25:230]
            # Table wood has R > G > B and moderate saturation
            r, g, b = band[..., 0].astype(int), band[..., 1].astype(int), band[..., 2].astype(int)
            is_table = (r > g + 8) & (g > b + 8) & (r < 175)
            grey = np.full_like(band, 82)
            # Moving white stripes synchronized with step
            stripe_shift = int(self._step * 1.5) % 16
            for col in range(stripe_shift, band.shape[1], 16):
                grey[:, col:col + 1] = 155
            band[is_table] = grey[is_table]
            rgb[95:185, 25:230] = band
            out["front_rgb"] = rgb

        # Brief front-camera occlusion
        occ = self.spec.get("occlude")
        if occ and int(occ[0]) <= self._step <= int(occ[1]):
            if "front_rgb" in out:
                rgb = out["front_rgb"].copy()
                rgb[70:170, 70:185] = 40
                out["front_rgb"] = rgb
            if "front_depth" in out:
                dep = out["front_depth"].copy()
                dep[70:170, 70:185] = 250
                out["front_depth"] = dep
        return out


def make(env, spec: dict, log=print):
    return BinFillInjector(env, spec, log=log)
