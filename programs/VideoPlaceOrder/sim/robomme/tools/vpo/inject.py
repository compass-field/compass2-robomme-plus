"""Scene-change and appearance injector for original RoboMME VideoPlaceOrder (offline test harness only).

Reproduces RoboMME-Plus patterns and harder unseen stress conditions on original RoboMME episodes while keeping the
original evaluator 100% consistent (moving the actual target_target / target_cube actors).

Spec JSON keys (all optional, combinable):
  exec_swaps: list of {"start": int, "dur": int, "other_idx": int, "lane": float}
              smoothly swaps env.target_target with env.targets_not_true[other_idx] along a two-lane arc
  exec_shift: {"start": int, "dur": int, "delta": [dx, dy]}
              smoothly slides env.target_target to a new free spot
  cube_nudge: {"step": int, "delta": [dx, dy]}
              displaces env.target_cube horizontally before pick
  light:      "tint_warm" | "tint_blue" | "dim" | "spot" | "grey_all"
              applies perceptual/lighting transform to front_rgb (and optionally wrist_rgb)
  occlude:    {"start": int, "dur": int}
              paints a transient closer depth+RGB occluder over target_target in front view (tests UNKNOWN handling)
"""
from __future__ import annotations

import numpy as np
import sapien


def _actor_pos(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _actor_quat(actor) -> np.ndarray:
    q = actor.pose.q
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


def _set_pos(actor, xyz):
    q = _actor_quat(actor)
    actor.set_pose(sapien.Pose(p=np.asarray(xyz, dtype=float).tolist(), q=q.tolist()))


class VPOInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.k = 0
        self.record = {"spec": self.spec, "events": []}
        self._swap_states = []
        for sw in self.spec.get("exec_swaps", []):
            self._swap_states.append({
                "start": int(sw.get("start", 20)),
                "dur": int(sw.get("dur", 30)),
                "other_idx": int(sw.get("other_idx", 0)),
                "lane": float(sw.get("lane", 0.09)),
                "init": False,
                "a0": None,
                "b0": None,
                "other": None,
            })
        sh = self.spec.get("exec_shift")
        self._shift = None
        if sh:
            self._shift = {
                "start": int(sh.get("start", 25)),
                "dur": int(sh.get("dur", 25)),
                "delta": np.asarray(sh.get("delta", [0.09, 0.05]), dtype=float),
                "init": False,
                "p0": None,
            }
        self._nudged = False
        # Precompute spotlight gain map deterministically
        H, W = 256, 256
        v, u = np.mgrid[0:H, 0:W]
        gain = np.full((H, W), 0.30, dtype=np.float32)
        gain += 1.45 * np.exp(-((u - 90) ** 2 + (v - 110) ** 2) / (2 * 55.0 ** 2))
        gain += 1.25 * np.exp(-((u - 190) ** 2 + (v - 155) ** 2) / (2 * 45.0 ** 2))
        self._spot_gain = gain[..., None]

    def before_step(self, k: int):
        self.k = k
        target = getattr(self.u, "target_target", None)
        others = list(getattr(self.u, "targets_not_true", []))
        cube = getattr(self.u, "target_cube", None)

        # 1) Execution swaps (smooth two-lane curved arc, identical physics to swap_flat_two_lane)
        for idx, sw in enumerate(self._swap_states):
            if target is None or not others:
                break
            if k >= sw["start"] and k <= sw["start"] + sw["dur"]:
                if not sw["init"]:
                    sw["init"] = True
                    sw["other"] = others[sw["other_idx"] % len(others)]
                    sw["a0"] = _actor_pos(target).copy()
                    sw["b0"] = _actor_pos(sw["other"]).copy()
                    self.record["events"].append({
                        "step": k, "type": f"exec_swap_{idx}_start",
                        "a0": sw["a0"][:2].round(3).tolist(), "b0": sw["b0"][:2].round(3).tolist(),
                    })
                u = (k - sw["start"]) / max(1, sw["dur"])
                # Smoothstep progress
                s = 3 * u * u - 2 * u * u * u
                a0, b0 = sw["a0"], sw["b0"]
                diff = b0[:2] - a0[:2]
                norm = float(np.linalg.norm(diff)) + 1e-9
                perp = np.array([-diff[1] / norm, diff[0] / norm])
                arc = sw["lane"] * np.sin(np.pi * s)
                pa = a0.copy()
                pa[:2] = (1 - s) * a0[:2] + s * b0[:2] + arc * perp
                pb = b0.copy()
                pb[:2] = (1 - s) * b0[:2] + s * a0[:2] - arc * perp
                _set_pos(target, pa)
                _set_pos(sw["other"], pb)
                if k == sw["start"] + sw["dur"]:
                    self.record["events"].append({
                        "step": k, "type": f"exec_swap_{idx}_end",
                        "target_now": pa[:2].round(3).tolist(),
                    })

        # 2) Non-slot shift
        if self._shift is not None and target is not None:
            sh = self._shift
            if k >= sh["start"] and k <= sh["start"] + sh["dur"]:
                if not sh["init"]:
                    sh["init"] = True
                    sh["p0"] = _actor_pos(target).copy()
                    # Ensure destination does not overlap any other target (would violate evaluator disjointness)
                    other_pts = [_actor_pos(t)[:2] for t in others]
                    cand_deltas = [sh["delta"], -sh["delta"], np.array([sh["delta"][0], -sh["delta"][1]]),
                                   np.array([-sh["delta"][0], sh["delta"][1]]), np.array([0.0, 0.12]), np.array([0.0, -0.12])]
                    best_d = sh["delta"]
                    best_clr = -1.0
                    for cd in cand_deltas:
                        p1 = np.clip(sh["p0"][:2] + cd, [-0.24, -0.26], [0.18, 0.26])
                        clr = min((float(np.linalg.norm(p1 - op)) for op in other_pts), default=1.0)
                        if clr > best_clr and float(np.linalg.norm(p1 - sh["p0"][:2])) >= 0.06:
                            best_clr = clr
                            best_d = p1 - sh["p0"][:2]
                    sh["delta"] = best_d
                    self.record["events"].append({"step": k, "type": "exec_shift_start", "p0": sh["p0"][:2].round(3).tolist()})
                u = (k - sh["start"]) / max(1, sh["dur"])
                s = 3 * u * u - 2 * u * u * u
                p = sh["p0"].copy()
                p[:2] = sh["p0"][:2] + s * sh["delta"]
                _set_pos(target, p)
                if k == sh["start"] + sh["dur"]:
                    self.record["events"].append({"step": k, "type": "exec_shift_end", "p1": p[:2].round(3).tolist()})

        # 3) Cube nudge
        cn = self.spec.get("cube_nudge")
        if cn and not self._nudged and cube is not None and k == int(cn.get("step", 15)):
            self._nudged = True
            p0 = _actor_pos(cube).copy()
            delta = np.asarray(cn.get("delta", [0.06, -0.05]), dtype=float)
            p1 = p0.copy()
            p1[:2] = np.clip(p0[:2] + delta, [-0.28, -0.25], [0.18, 0.25])
            _set_pos(cube, p1)
            self.record["events"].append({
                "step": k, "type": "cube_nudge",
                "p0": p0[:2].round(3).tolist(), "p1": p1[:2].round(3).tolist(),
            })

    def _apply_light(self, rgb: np.ndarray, mode: str) -> np.ndarray:
        x = rgb.astype(np.float32)
        if mode == "tint_warm":
            x = x * np.array([1.35, 1.05, 0.55], dtype=np.float32)
        elif mode == "tint_blue":
            x = x * np.array([0.55, 0.95, 1.35], dtype=np.float32)
        elif mode == "dim":
            x = x * 0.35
        elif mode == "spot":
            x = x * self._spot_gain
        elif mode == "grey_all":
            g = x.mean(axis=-1, keepdims=True)
            x = np.repeat(g, 3, axis=-1)
        return np.clip(x, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        light = self.spec.get("light")
        if light:
            if "front_rgb" in obs and obs["front_rgb"] is not None:
                obs["front_rgb"] = self._apply_light(obs["front_rgb"], light)
            if self.spec.get("light_wrist", False) and "wrist_rgb" in obs and obs["wrist_rgb"] is not None:
                obs["wrist_rgb"] = self._apply_light(obs["wrist_rgb"], light)

        oc = self.spec.get("occlude")
        if oc and self.k >= int(oc.get("start", 10)) and self.k < int(oc.get("start", 10)) + int(oc.get("dur", 15)):
            # Paint an occluding patch over the center of the front camera view (closer depth)
            target = getattr(self.u, "target_target", None)
            if target is not None and "front_depth" in obs and "front_camera_extrinsic" in obs:
                p = _actor_pos(target)
                E = np.asarray(obs["front_camera_extrinsic"], dtype=float)
                cam = E[:, :3] @ p + E[:, 3]
                if cam[2] > 0.1:
                    u = int(round(128.0 + 128.0 * cam[0] / cam[2]))
                    v = int(round(128.0 + 128.0 * cam[1] / cam[2]))
                    r = 14
                    v0, v1 = max(0, v - r), min(256, v + r)
                    u0, u1 = max(0, u - r), min(256, u + r)
                    if v1 > v0 and u1 > u0:
                        d = obs["front_depth"].copy()
                        d[v0:v1, u0:u1] = max(100, int((cam[2] - 0.15) * 1000))
                        obs["front_depth"] = d
                        rgb = obs["front_rgb"].copy()
                        rgb[v0:v1, u0:u1] = 180
                        obs["front_rgb"] = rgb
        return obs


def make(env, spec: dict, log=print) -> VPOInjector:
    return VPOInjector(env, spec, log=log)
