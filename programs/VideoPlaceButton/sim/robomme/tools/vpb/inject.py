"""Synthetic Plus-pattern injector for original RoboMME VideoPlaceButton (offline test harness ONLY).

May read and modify original RoboMME simulator state (actors) to reproduce Plus patterns cleanly while
keeping the original RoboMME evaluator 100% consistent (since is_obj_dropped_onto reads actor poses live).
Never imported or called by the method code itself.
"""
from __future__ import annotations

import numpy as np
import sapien


def _actor_xy(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:2]


def _actor_xyz(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _actor_quat(actor) -> np.ndarray:
    q = actor.pose.q
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


def _set_actor_xy(actor, xy, z, quat):
    actor.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(z)], q=quat.tolist()))


class VpbInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 7)))
        self.record = {"spec": self.spec, "events": []}

        # Prepare swap schedules (if requested)
        self.swaps = []
        if self.spec.get("exec_swap"):
            cfg = self.spec["exec_swap"]
            if isinstance(cfg, dict):
                cfg = [cfg]
            for s in cfg:
                self.swaps.append({
                    "start": int(s.get("start", 25)),
                    "dur": int(s.get("dur", 28)),
                    "n_pairs": int(s.get("n_pairs", 1)),
                    "lane": float(s.get("lane", 0.09)),
                    "occlude_depth": bool(s.get("occlude_depth", False)),
                    "inited": False,
                    "done": False,
                    "pairs": [],
                })

        # Prepare non-slot target shift
        self.shift = None
        if self.spec.get("exec_shift"):
            sc = self.spec["exec_shift"]
            self.shift = {
                "start": int(sc.get("start", 30)),
                "dur": int(sc.get("dur", 24)),
                "dist": float(sc.get("dist", 0.11)),
                "inited": False,
                "done": False,
            }

        # Prepare cube shift before grasp
        self.cube_shift = None
        if self.spec.get("cube_shift"):
            cc = self.spec["cube_shift"]
            self.cube_shift = {
                "start": int(cc.get("start", 8)),
                "dur": int(cc.get("dur", 12)),
                "dist": float(cc.get("dist", 0.08)),
                "inited": False,
                "done": False,
            }

        self.cur_step = 0
        self._occlude_active = False

    def _init_swap(self, sw):
        u = self.u
        t_true = u.target_target
        others = list(u.targets_not_true)
        if not others:
            sw["done"] = True
            return
        # Always include target_target in pair 0 so the method MUST track it!
        partner = others[0]
        pairs = [(t_true, partner)]
        if sw["n_pairs"] >= 2 and len(others) >= 3:
            pairs.append((others[1], others[2]))
        sw["pairs"] = []
        for a, b in pairs:
            pa, pb = _actor_xyz(a), _actor_xyz(b)
            qa, qb = _actor_quat(a), _actor_quat(b)
            sw["pairs"].append((a, b, pa, pb, qa, qb))
        sw["inited"] = True
        self.record["events"].append({
            "kind": "exec_swap_start", "step": self.cur_step,
            "n_pairs": len(sw["pairs"]),
            "a0": sw["pairs"][0][2][:2].round(3).tolist(),
            "b0": sw["pairs"][0][3][:2].round(3).tolist(),
        })
        self.log(f"[inject] step {self.cur_step}: exec_swap start ({len(sw['pairs'])} pair(s), dur={sw['dur']})")

    def _step_swap(self, sw, k: int):
        if sw["done"] or k < sw["start"]:
            return
        if not sw["inited"]:
            self._init_swap(sw)
            if sw["done"]:
                return
        frac = min(1.0, max(0.0, (k - sw["start"] + 1) / max(1, sw["dur"])))
        # Smoothstep easing
        s = frac * frac * (3.0 - 2.0 * frac)
        arch = sw["lane"] * np.sin(np.pi * frac)
        if sw["occlude_depth"] and 0.15 <= frac <= 0.85:
            self._occlude_active = True
        for a, b, pa, pb, qa, qb in sw["pairs"]:
            d = pb[:2] - pa[:2]
            dn = float(np.linalg.norm(d))
            perp = np.array([-d[1], d[0]]) / max(1e-6, dn)
            xya = (1.0 - s) * pa[:2] + s * pb[:2] + perp * arch
            xyb = (1.0 - s) * pb[:2] + s * pa[:2] - perp * arch
            _set_actor_xy(a, xya, pa[2], qa)
            _set_actor_xy(b, xyb, pb[2], qb)
        if frac >= 1.0:
            sw["done"] = True
            self.record["events"].append({"kind": "exec_swap_end", "step": k})
            self.log(f"[inject] step {k}: exec_swap complete")

    def _step_shift(self, k: int):
        sh = self.shift
        if sh is None or sh["done"] or k < sh["start"]:
            return
        if not sh["inited"]:
            t_true = self.u.target_target
            p0 = _actor_xyz(t_true)
            q0 = _actor_quat(t_true)
            # Pick a free direction away from all other objects & table bounds
            other_xys = [_actor_xy(o) for o in list(self.u.targets_not_true) + list(self.u.all_cubes)]
            if hasattr(self.u, "button"):
                other_xys.append(_actor_xy(self.u.button))
            best_p1, best_clear = None, -1.0
            for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                cand = p0[:2] + sh["dist"] * np.array([np.cos(ang), np.sin(ang)])
                if not (-0.28 <= cand[0] <= 0.16 and -0.26 <= cand[1] <= 0.26):
                    continue
                clear = min((float(np.linalg.norm(cand - ox)) for ox in other_xys), default=1.0)
                if clear > best_clear:
                    best_clear, best_p1 = clear, cand
            if best_p1 is None:
                best_p1 = p0[:2] + np.array([0.0, 0.08 if p0[1] < 0 else -0.08])
            sh["p0"], sh["p1"], sh["q0"], sh["inited"] = p0, best_p1, q0, True
            self.record["events"].append({"kind": "exec_shift_start", "step": k, "from": p0[:2].round(3).tolist(), "to": best_p1.round(3).tolist()})
            self.log(f"[inject] step {k}: exec_shift {p0[:2].round(3).tolist()} -> {best_p1.round(3).tolist()}")
        frac = min(1.0, max(0.0, (k - sh["start"] + 1) / max(1, sh["dur"])))
        s = frac * frac * (3.0 - 2.0 * frac)
        xy = (1.0 - s) * sh["p0"][:2] + s * sh["p1"]
        _set_actor_xy(self.u.target_target, xy, sh["p0"][2], sh["q0"])
        if frac >= 1.0:
            sh["done"] = True

    def _step_cube_shift(self, k: int):
        cs = self.cube_shift
        if cs is None or cs["done"] or k < cs["start"]:
            return
        if not cs["inited"]:
            c = self.u.target_cube
            p0, q0 = _actor_xyz(c), _actor_quat(c)
            other_xys = [_actor_xy(o) for o in list(self.u.non_target_cubes) + list(self.u.targets)]
            best_p1, best_clear = None, -1.0
            for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                cand = p0[:2] + cs["dist"] * np.array([np.cos(ang), np.sin(ang)])
                if not (-0.24 <= cand[0] <= 0.14 and -0.22 <= cand[1] <= 0.22):
                    continue
                clear = min((float(np.linalg.norm(cand - ox)) for ox in other_xys), default=1.0)
                if clear > best_clear:
                    best_clear, best_p1 = clear, cand
            if best_p1 is None:
                best_p1 = p0[:2] + np.array([0.05, 0.0])
            cs["p0"], cs["p1"], cs["q0"], cs["inited"] = p0, best_p1, q0, True
            self.record["events"].append({"kind": "cube_shift_start", "step": k, "from": p0[:2].round(3).tolist(), "to": best_p1.round(3).tolist()})
            self.log(f"[inject] step {k}: cube_shift {p0[:2].round(3).tolist()} -> {best_p1.round(3).tolist()}")
        frac = min(1.0, max(0.0, (k - cs["start"] + 1) / max(1, cs["dur"])))
        s = frac * frac * (3.0 - 2.0 * frac)
        xy = (1.0 - s) * cs["p0"][:2] + s * cs["p1"]
        _set_actor_xy(self.u.target_cube, xy, cs["p0"][2], cs["q0"])
        if frac >= 1.0:
            cs["done"] = True

    def before_step(self, k: int):
        self.cur_step = k
        self._occlude_active = False
        for sw in self.swaps:
            self._step_swap(sw, k)
        self._step_shift(k)
        self._step_cube_shift(k)

    def _apply_rgb(self, rgb: np.ndarray) -> np.ndarray:
        out = rgb.astype(np.float32)
        mode = self.spec.get("rgb_mode")
        if not mode:
            return rgb
        modes = [mode] if isinstance(mode, str) else list(mode)
        for m in modes:
            if m == "ring_recolor":
                # Recolor purple rings (high R, low G, high B) to pink/red like Plus ep0 ring_colors!
                r, g, b = out[..., 0], out[..., 1], out[..., 2]
                purple = (r > 110) & (b > 130) & (g < 140) & ((r - g) > 35) & ((b - g) > 40)
                out[purple, 0] = np.clip(out[purple, 0] * 1.15, 0, 255)
                out[purple, 1] = np.clip(out[purple, 1] * 0.95, 0, 255)
                out[purple, 2] = np.clip(out[purple, 2] * 0.58, 0, 255)
            elif m == "dim":
                out *= 0.42
            elif m == "bright":
                out *= 1.55
            elif m == "tint_warm":
                out *= np.array([1.22, 1.0, 0.72], dtype=np.float32)
            elif m == "tint_blue":
                out *= np.array([0.75, 0.96, 1.25], dtype=np.float32)
            elif m == "spot":
                H, W = out.shape[:2]
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                gain = 0.45 + 1.15 * np.exp(-((xx - W * 0.35) ** 2 + (yy - H * 0.45) ** 2) / (2 * 60.0 ** 2))
                out *= gain[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def patch(self, o: dict) -> dict:
        if self.spec.get("rgb_mode"):
            for k in ("front_rgb", "wrist_rgb"):
                if k in o and o[k] is not None:
                    o[k] = self._apply_rgb(o[k])
        if self._occlude_active and "front_depth" in o and o["front_depth"] is not None:
            # Inject depth occlusion band over middle of table so depth tracker flags uncertainty -> tests rebuild!
            d = np.array(o["front_depth"], copy=True)
            d[60:210, 40:215] = 350   # 0.35m occluder in front of table
            o["front_depth"] = d
        return o


def make(env, spec: dict, log=print):
    return VpbInjector(env, spec, log=log)
