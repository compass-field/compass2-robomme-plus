"""StopCube task field for Compass2 (`tasks.sc_plus`).

Geometry-first perception + online cube tracking + precision-timed button press:
1. At reset, back-projects front RGB-D to locate the static purple/white target disc
   (top_z ~ 0.017 m), the static grey/white push-button (top_z ~ 0.034 m), and the
   moving cube (top_z ~ 0.032 m). Uses proactive high-effort VLM verification via
   AnswerSheet only when geometric identification margin is low (with fast safe
   fallback if the broker is unreachable), and confirms button vs cube via live
   motion in the first execution steps.
2. Moves the closed gripper to hover directly over the button cap (z = 0.068 m).
3. Tracks the cube's 3D centroid every step, projects it onto the motion axis through
   the target disc, counts crossings with hysteresis, and predicts exact arrival at
   the N-th crossing via local linear regression near s = 0 (where sinusoidal motion
   has zero curvature).
4. Fires a deterministic vertical button-press primitive with calibrated lead time,
   then lifts clear and verifies the cube stopped.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import perception
from field import Stage, Workspace
from tasks.answer_sheet import AnswerSheet
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="StopCube",
    build_plus="tasks.sc_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 4},
)

WORD_TO_N = {
    "first": 1,
    "once": 1,
    "second": 2,
    "twice": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}

# Calibrated from all 25 StopCube train demos:
# Top-cap pixels of the button (z >= top_z - 0.004) have median offset (-0.0038, +0.0029)
# relative to the true button center pressed by the expert.
BTN_TOP_OFFSET = np.array([-0.0035, 0.0025], dtype=float)

# Hover height above button (m), press depth (m), lift height (m)
Z_HOVER = 0.068
Z_PRESS = 0.020
Z_LIFT = 0.160

# Press descent step size (m/step) and calibrated lead steps from Z_HOVER -> button trigger (z ~ 0.031)
# Measured on val 0-11: lead_actual = 5..6 steps from trigger_press at z=0.068 to cube stop.
PRESS_DZ = 0.013
DEFAULT_LEAD_STEPS = 5.5

RETRY_OFFSETS = [
    np.array([0.0, 0.0]),
    np.array([-0.008, 0.0]),
    np.array([0.008, 0.0]),
    np.array([0.0, -0.008]),
    np.array([0.0, 0.008]),
]


def parse_target_count(instruction: str) -> int:
    """Parse the required crossing ordinal N from the task instruction."""
    low = (instruction or "").lower()
    for word, n in WORD_TO_N.items():
        if re.search(rf"\b{word}\b", low):
            return n
    m = re.search(r"\b(\d+)(?:st|nd|rd|th)?\b", low)
    if m:
        return max(1, int(m.group(1)))
    return 1


def _hsv_sat(rgb: np.ndarray) -> np.ndarray:
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype=np.float64)
    return hsv[..., 1] / 255.0


def _detect_scene_objects(rgb: np.ndarray, depth_mm: np.ndarray, extrinsic: np.ndarray, K: np.ndarray):
    """Detect target disc and raised geometric blobs (button, cube) from front RGB-D."""
    world = perception.backproject(depth_mm, extrinsic, K)
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    valid = np.isfinite(z) & (x > -0.39) & (x < 0.35) & (y > -0.45) & (y < 0.45)
    sat = _hsv_sat(rgb)
    struct = np.ones((3, 3), dtype=int)

    # 1. Target disc: low raised disc at z in [0.010, 0.024] (0.017 m in all demos)
    tgt_mask = valid & (z >= 0.010) & (z <= 0.024)
    lbl_t, n_t = ndimage.label(tgt_mask, structure=struct)
    tgt_cands = []
    for i in range(1, n_t + 1):
        m = lbl_t == i
        cnt = int(m.sum())
        if cnt < 40:
            continue
        zs = z[m]
        top_z = float(np.percentile(zs, 90))
        if not (0.012 <= top_z <= 0.022):
            continue
        cx, cy = float(np.median(x[m])), float(np.median(y[m]))
        vs, us = np.where(m)
        col = perception.colour_name(rgb[m].mean(axis=0))
        score = cnt + (200.0 if col in ("purple", "magenta", "white", "grey") else 0.0)
        tgt_cands.append({
            "xy": np.array([cx, cy], dtype=float),
            "top_z": top_z,
            "n_pixels": cnt,
            "colour": col,
            "bbox": [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())],
            "score": score,
        })

    target = max(tgt_cands, key=lambda c: c["score"]) if tgt_cands else None
    if target is None:
        # Fallback to perception.detect_regions
        regs = perception.detect_regions(rgb, depth_mm, extrinsic, K)
        if regs:
            r = min(regs, key=lambda reg: abs(reg.top_z - 0.017))
            target = {
                "xy": np.array(r.centre[:2], dtype=float),
                "top_z": float(r.top_z),
                "n_pixels": int(r.n_pixels),
                "colour": r.colour,
                "bbox": list(r.bbox),
                "score": 1.0,
            }

    # 2. Raised blobs (button + cube): z in [0.022, 0.052]
    raised_mask = valid & (z >= 0.022) & (z <= 0.052)
    lbl_r, n_r = ndimage.label(raised_mask, structure=struct)
    raised = []
    for i in range(1, n_r + 1):
        m = lbl_r == i
        cnt = int(m.sum())
        if cnt < 25:
            continue
        xs, ys, zs = x[m], y[m], z[m]
        top_z = float(np.percentile(zs, 95))
        top_m = zs >= (top_z - 0.004)
        if int(top_m.sum()) < 5:
            top_m = np.ones_like(zs, dtype=bool)
        top_xy = np.array([float(np.median(xs[top_m])), float(np.median(ys[top_m]))], dtype=float)
        centre_xy = np.array([float(np.median(xs)), float(np.median(ys))], dtype=float)
        mean_sat = float(np.mean(sat[m]))
        col = perception.colour_name(rgb[m].mean(axis=0))
        vs, us = np.where(m)
        # Button score: neutral grey/white, top_z ~ 0.034, larger area, x in [-0.29, -0.12]
        sat_score = max(0.0, 0.25 - mean_sat) * 12.0
        z_score = -abs(top_z - 0.034) * 250.0
        area_score = min(cnt, 280) / 280.0
        x_score = 1.2 if (-0.29 <= centre_xy[0] <= -0.12) else 0.0
        btn_score = sat_score + z_score + area_score + x_score
        raised.append({
            "id": len(raised) + 1,
            "xy": centre_xy,
            "top_xy": top_xy,
            "top_z": top_z,
            "n_pixels": cnt,
            "mean_sat": mean_sat,
            "colour": col,
            "bbox": [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())],
            "btn_score": btn_score,
        })

    return target, raised


def _track_cube_xy(
    depth_mm: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray,
    btn_xy: np.ndarray,
    tcp_p: np.ndarray,
    last_xy: np.ndarray | None,
) -> np.ndarray | None:
    """Fast depth-based 3D centroid tracker for the moving cube."""
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], axis=-1)
    R, t = extrinsic[:, :3], extrinsic[:, 3]
    world = (cam - t) @ R
    x, y, z = world[..., 0], world[..., 1], world[..., 2]

    mask = (d > 0) & (x > -0.38) & (x < 0.35) & (y > -0.45) & (y < 0.45) & (z >= 0.023) & (z <= 0.042)
    mask &= np.hypot(x - btn_xy[0], y - btn_xy[1]) > 0.052
    if tcp_p is not None and tcp_p[2] < 0.09:
        mask &= np.hypot(x - tcp_p[0], y - tcp_p[1]) > 0.045

    if int(mask.sum()) < 8:
        return None

    if last_xy is not None:
        near = mask & (np.hypot(x - last_xy[0], y - last_xy[1]) < 0.085)
        if int(near.sum()) >= 8:
            mask = near

    xs, ys, zs = x[mask], y[mask], z[mask]
    z_cut = float(np.percentile(zs, 65))
    top = zs >= z_cut
    if int(top.sum()) < 5:
        top = np.ones_like(zs, dtype=bool)
    return np.array([float(np.median(xs[top])), float(np.median(ys[top]))], dtype=float)


def _interp_line(p0: np.ndarray, p1: np.ndarray, step_size: float, max_pts: int = 8) -> list[np.ndarray]:
    dist = float(np.linalg.norm(p1 - p0))
    if dist < 1e-4:
        return [p1.copy()]
    n = max(1, int(np.ceil(dist / step_size)))
    k = min(n, max_pts)
    return [p0 + (p1 - p0) * (i / n) for i in range(1, k + 1)]


class StopCubeField:
    """Precision-timed potential field + forced primitive controller for StopCube."""

    def __init__(
        self,
        ctx,
        target_n: int,
        target_xy: np.ndarray,
        button_blob: dict,
        cube_blob: dict | None,
        raised_blobs: list[dict],
        sheet: AnswerSheet | None = None,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.target_n = int(target_n)
        self.target_xy = np.asarray(target_xy, dtype=float)
        self.btn_blob = dict(button_blob)
        self.raised_blobs = list(raised_blobs)
        self.sheet = sheet

        self.btn_xy = np.asarray(button_blob["xy"], dtype=float)
        self.press_xy = np.asarray(button_blob["top_xy"], dtype=float) + BTN_TOP_OFFSET
        self.retry_idx = 0

        self.lead_steps = float(ctx.opts.get("lead_steps", DEFAULT_LEAD_STEPS))
        self.z_hover = float(ctx.opts.get("z_hover", Z_HOVER))
        self.z_press = float(ctx.opts.get("z_press", Z_PRESS))
        self.z_lift = float(ctx.opts.get("z_lift", Z_LIFT))

        # State machine: approach_hover -> poised_wait -> press_button -> done_hold
        self.phase = "approach_hover"
        self._changed = True
        self._press_started_step = None
        self._dipped_low = False
        self._btn_confirmed = False
        self._cube_stopped_step = None
        self._cube_stop_dist = None

        # Cube tracking state
        self.cube_xy0 = np.asarray(cube_blob["xy"], dtype=float) if cube_blob is not None else None
        self.last_cube_xy = self.cube_xy0.copy() if self.cube_xy0 is not None else None
        self.u_dir = None
        if self.cube_xy0 is not None:
            d0 = self.target_xy - self.cube_xy0
            if np.linalg.norm(d0) > 0.03:
                self.u_dir = d0 / np.linalg.norm(d0)

        self.cube_hist: list[tuple[int, np.ndarray]] = []
        self.s_hist: list[tuple[int, float]] = []
        self.crossings_seen = 0
        self.crossing_steps: list[float] = []
        self.armed_side = -1  # starts on negative side (s(0) ~ -0.30)

        # Record frame-0 cube position
        if self.cube_xy0 is not None:
            self.cube_hist.append((0, self.cube_xy0.copy()))
            if self.u_dir is not None:
                s0 = float(np.dot(self.cube_xy0 - self.target_xy, self.u_dir))
                self.s_hist.append((0, s0))
                self.armed_side = -1 if s0 < -0.025 else (1 if s0 > 0.025 else 0)

        self._stages = self._make_stages()

    def _active_press_xy(self) -> np.ndarray:
        off = RETRY_OFFSETS[min(self.retry_idx, len(RETRY_OFFSETS) - 1)]
        return self.press_xy + off

    def _make_stages(self) -> dict[str, Stage]:
        pxy = self._active_press_xy()
        g_hover = np.array([pxy[0], pxy[1], self.z_hover], dtype=float)
        g_press = np.array([pxy[0], pxy[1], self.z_press], dtype=float)
        g_lift = np.array([pxy[0], pxy[1], self.z_lift], dtype=float)
        return {
            "approach_hover": Stage(
                "approach_hover", g_hover, [0.02, 0.02, 0.02],
                Workspace(g_hover, 0.04, self.z_hover + 0.05), [],
                prompt=self.ctx.instruction, gripper=-1.0,
            ),
            "poised_wait": Stage(
                "poised_wait", g_hover, [0.015, 0.015, 0.015],
                Workspace(g_hover, 0.03, self.z_hover + 0.03), [],
                prompt=self.ctx.instruction, gripper=-1.0,
            ),
            "press_button": Stage(
                "press_button", g_press, [0.015, 0.015, 0.015],
                Workspace(g_press, 0.04, self.z_lift + 0.05), [],
                prompt=self.ctx.instruction, gripper=-1.0,
            ),
            "done_hold": Stage(
                "done_hold", g_lift, [0.02, 0.02, 0.02],
                Workspace(g_lift, 0.05, self.z_lift + 0.08), [],
                prompt=self.ctx.instruction, gripper=-1.0,
            ),
        }

    def stage(self) -> Stage:
        return self._stages[self.phase]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def _maybe_confirm_button_by_motion(self, o) -> list[str]:
        """In steps 4..14, verify button is static and cube is moving; swap if needed."""
        if self._btn_confirmed or o.step < 4 or o.step > 16 or len(self.raised_blobs) < 2:
            return []
        world = perception.backproject(o.depth, o.extrinsic, perception.K_DEFAULT)
        x, y, z = world[..., 0], world[..., 1], world[..., 2]
        valid = np.isfinite(z) & (z >= 0.023) & (z <= 0.046)
        # Check if pixels still exist at initial button position
        btn_still = int((valid & (np.hypot(x - self.btn_xy[0], y - self.btn_xy[1]) < 0.030)).sum())
        if btn_still >= 40:
            self._btn_confirmed = True
            return []
        # Button moved! That means our initial button was actually the cube. Find the static blob!
        for b in self.raised_blobs:
            bxy = np.asarray(b["xy"], dtype=float)
            if np.linalg.norm(bxy - self.btn_xy) < 0.04:
                continue
            cnt = int((valid & (np.hypot(x - bxy[0], y - bxy[1]) < 0.030)).sum())
            if cnt >= 40:
                old_btn = self.btn_blob
                self.btn_blob = dict(b)
                self.btn_xy = bxy
                self.press_xy = np.asarray(b["top_xy"], dtype=float) + BTN_TOP_OFFSET
                self.cube_xy0 = np.asarray(old_btn["xy"], dtype=float)
                self.last_cube_xy = self.cube_xy0.copy()
                d0 = self.target_xy - self.cube_xy0
                if np.linalg.norm(d0) > 0.03:
                    self.u_dir = d0 / np.linalg.norm(d0)
                self.cube_hist = [(0, self.cube_xy0.copy())]
                self.s_hist = []
                self.crossings_seen = 0
                self.armed_side = -1
                self._btn_confirmed = True
                self._stages = self._make_stages()
                self._changed = True
                return [f"motion_swap: button -> {self.btn_xy.round(3).tolist()}"]
        return []

    def _estimate_velocity_and_eta(self) -> tuple[float | None, float | None]:
        """Ordinary least squares linear fit of s(t) over the last 5 samples."""
        if len(self.s_hist) < 4:
            return None, None
        recent = self.s_hist[-5:]
        ts = np.array([t for t, _ in recent], dtype=float)
        ss = np.array([s for _, s in recent], dtype=float)
        t_mean = ts.mean()
        dt = ts - t_mean
        denom = float(np.dot(dt, dt))
        if denom < 1e-6:
            return None, None
        v_s = float(np.dot(dt, ss - ss.mean()) / denom)
        s_now = float(ss[-1])
        # Approaching target iff s and v_s have opposite signs
        if abs(v_s) < 0.0008:
            return v_s, None
        eta = -s_now / v_s
        return v_s, eta

    def _update_cube_tracker(self, o) -> list[str]:
        ev = []
        cxy = _track_cube_xy(o.depth, o.extrinsic, perception.K_DEFAULT, self.btn_xy, o.p, self.last_cube_xy)
        if cxy is None:
            return ev
        self.last_cube_xy = cxy
        self.cube_hist.append((o.step, cxy))
        if self.cube_xy0 is None:
            self.cube_xy0 = cxy.copy()
        if self.u_dir is None:
            d0 = self.target_xy - self.cube_xy0
            if np.linalg.norm(d0) > 0.03:
                self.u_dir = d0 / np.linalg.norm(d0)
        if self.u_dir is None:
            return ev

        s = float(np.dot(cxy - self.target_xy, self.u_dir))
        s_prev = self.s_hist[-1][1] if self.s_hist else s
        t_prev = self.s_hist[-1][0] if self.s_hist else o.step
        self.s_hist.append((o.step, s))

        # Detect crossing with hysteresis
        crossed = False
        if self.armed_side == -1 and s >= 0.0:
            crossed = True
        elif self.armed_side == 1 and s <= 0.0:
            crossed = True

        if crossed:
            self.crossings_seen += 1
            self.armed_side = 0
            frac = abs(s_prev) / (abs(s_prev) + abs(s) + 1e-9)
            t_cross = t_prev + frac * max(1, o.step - t_prev)
            self.crossing_steps.append(round(float(t_cross), 2))
            ev.append(f"crossing #{self.crossings_seen} at t={t_cross:.1f} (s={s:+.4f})")
        elif self.armed_side == 0:
            if s > 0.030:
                self.armed_side = 1
            elif s < -0.030:
                self.armed_side = -1

        # Detect if cube has stopped after press started
        if self._press_started_step is not None and self._cube_stopped_step is None and len(self.cube_hist) >= 4:
            p_now = self.cube_hist[-1][1]
            p_old = self.cube_hist[-3][1]
            if float(np.linalg.norm(p_now - p_old)) < 0.0015:
                self._cube_stopped_step = o.step - 2
                self._cube_stop_dist = float(np.linalg.norm(p_now - self.target_xy))
                ev.append(
                    f"cube_stopped t~{self._cube_stopped_step} dist={self._cube_stop_dist:.4f} "
                    f"(lead_actual={self._cube_stopped_step - self._press_started_step})"
                )
        return ev

    def update(self, o) -> list[str]:
        ev = []
        ev.extend(self._maybe_confirm_button_by_motion(o))
        ev.extend(self._update_cube_tracker(o))

        pxy = self._active_press_xy()
        xy_err = float(np.hypot(o.p[0] - pxy[0], o.p[1] - pxy[1]))
        z_err = abs(float(o.p[2]) - self.z_hover)

        if self.phase == "approach_hover":
            if xy_err < 0.009 and z_err < 0.009 and o.finger < 0.012:
                self.phase = "poised_wait"
                self._changed = True
                ev.append(f"poised at z={o.p[2]:.4f}")

        if self.phase in ("poised_wait", "approach_hover") and xy_err < 0.014 and o.p[2] < 0.115:
            # Check press trigger!
            v_s, eta = self._estimate_velocity_and_eta()
            s_now = self.s_hist[-1][1] if self.s_hist else None
            # Adjust lead time slightly if robot is still slightly above z_hover
            extra_z = max(0.0, float(o.p[2]) - self.z_hover)
            eff_lead = self.lead_steps + extra_z / PRESS_DZ

            approaching = (
                self.armed_side != 0
                and s_now is not None
                and v_s is not None
                and ((self.armed_side == -1 and s_now < 0 and v_s > 0.0008)
                     or (self.armed_side == 1 and s_now > 0 and v_s < -0.0008))
            )
            trigger = False
            if self.crossings_seen == self.target_n - 1 and approaching and eta is not None:
                if abs(s_now) < 0.18 and 0.0 <= eta <= eff_lead:
                    trigger = True
                elif abs(s_now) < 0.015:
                    trigger = True

            if trigger:
                self.phase = "press_button"
                self._changed = True
                self._press_started_step = o.step
                self._dipped_low = False
                ev.append(
                    f"trigger_press N={self.target_n} step={o.step} s={s_now:+.4f} "
                    f"v={0.0 if v_s is None else v_s:+.5f} eta={-1.0 if eta is None else eta:.2f} "
                    f"lead={eff_lead:.2f} z={o.p[2]:.4f}"
                )

        elif self.phase == "press_button":
            if o.p[2] < 0.032:
                self._dipped_low = True
            if self._dipped_low and o.p[2] > 0.145:
                # Verify whether cube stopped
                still_moving = False
                if len(self.cube_hist) >= 5:
                    disp = float(np.linalg.norm(self.cube_hist[-1][1] - self.cube_hist[-4][1]))
                    if disp > 0.008:
                        still_moving = True
                if still_moving and self.retry_idx + 1 < len(RETRY_OFFSETS):
                    self.retry_idx += 1
                    self._stages = self._make_stages()
                    self.phase = "approach_hover"
                    self._changed = True
                    self._press_started_step = None
                    ev.append(f"cube_still_moving -> retry #{self.retry_idx}")
                else:
                    self.phase = "done_hold"
                    self._changed = True
                    ev.append(f"press_complete z={o.p[2]:.4f}")

        return ev

    def forced_plan(self, o):
        pxy = self._active_press_xy()
        if self.phase == "approach_hover":
            goal = np.array([pxy[0], pxy[1], self.z_hover], dtype=float)
            pts = _interp_line(o.p, goal, step_size=0.020, max_pts=8)
            return {"name": "approach button hover", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "poised_wait":
            goal = np.array([pxy[0], pxy[1], self.z_hover], dtype=float)
            # 8-step hold; stage_changed() clears the queue on the exact trigger step
            pts = [goal.copy() for _ in range(8)]
            return {"name": "poised wait above button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "press_button":
            z0 = float(o.p[2])
            # Straight down to Z_PRESS, hold 4 steps, lift straight up to Z_LIFT
            n_dn = max(1, int(np.ceil(max(0.0, z0 - self.z_press) / PRESS_DZ)))
            zs_dn = np.linspace(z0, self.z_press, n_dn + 1)[1:]
            zs_hold = [self.z_press] * 4
            n_up = max(1, int(np.ceil((self.z_lift - self.z_press) / 0.014)))
            zs_up = np.linspace(self.z_press, self.z_lift, n_up + 1)[1:]
            all_z = list(zs_dn) + zs_hold + list(zs_up)
            pts = [np.array([pxy[0], pxy[1], float(zz)], dtype=float) for zz in all_z]
            return {"name": "contact: press stop button", "points": pts, "grippers": [-1.0] * len(pts)}

        # done_hold
        goal = np.array([pxy[0], pxy[1], self.z_lift], dtype=float)
        pts = [goal.copy() for _ in range(16)]
        return {"name": "done hold above button", "points": pts, "grippers": [-1.0] * len(pts)}

    def gripper(self, o, cmd):
        return -1.0

    def ledger(self):
        return {
            "stage": self.phase,
            "target_n": self.target_n,
            "crossings_seen": self.crossings_seen,
            "crossing_steps": self.crossing_steps,
            "press_started_step": self._press_started_step,
            "cube_stopped_step": self._cube_stopped_step,
            "cube_stop_dist": None if self._cube_stop_dist is None else round(self._cube_stop_dist, 4),
            "btn_xy": self.btn_xy.round(4).tolist(),
            "press_xy": self._active_press_xy().round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "vlm": self.sheet.stats() if self.sheet is not None else {"calls": 0},
        }


def build_plus(ctx):
    """Build StopCubeField from reset RGB-D and instruction."""
    target_n = parse_target_count(ctx.instruction)
    rgb0 = ctx.reset["rgb"]
    depth0 = ctx.reset["depth"]
    ext0 = ctx.reset["extrinsic"]
    K = perception.K_DEFAULT

    target, raised = _detect_scene_objects(rgb0, depth0, ext0, K)
    if target is None or not raised:
        raise RuntimeError(f"StopCube scene perception failed (target={target is not None}, raised={len(raised)})")

    raised_sorted = sorted(raised, key=lambda r: r["btn_score"], reverse=True)
    btn_blob = raised_sorted[0]
    cube_blob = raised_sorted[1] if len(raised_sorted) >= 2 else None

    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        timeout=45,
        retries=0,
        cache_dir=Path(ctx.out) / "vlm_cache",
        log=ctx.log,
    )

    # Proactive high-effort VLM disambiguation when geometric margin is low
    # (e.g., grey cube with similar saturation/height to button, or >2 raised blobs)
    margin = (
        raised_sorted[0]["btn_score"] - raised_sorted[1]["btn_score"]
        if len(raised_sorted) >= 2
        else 99.0
    )
    need_vlm = (len(raised_sorted) != 2) or (margin < 1.5) or (btn_blob["mean_sat"] > 0.18)
    if need_vlm and len(raised_sorted) >= 2:
        cands = [
            {
                "id": r["id"],
                "bbox": r["bbox"],
                "colour": r["colour"],
                "top_cm": round(r["top_z"] * 100.0, 2),
                "xy": [round(v, 3) for v in r["xy"]],
            }
            for r in raised_sorted
        ]
        ans = sheet.ask(
            "Which numbered object is the white/grey square push-button on the table (not the cube)?",
            candidates=cands,
            current=rgb0,
            hint=f"geometric score prefers {btn_blob['id']} (margin={margin:.2f})",
            n_answers=1,
            tag="verify_button",
        )
        if ans.ok and ans.ids and ans.confidence != "low":
            by_id = {r["id"]: r for r in raised_sorted}
            if ans.ids[0] in by_id:
                btn_blob = by_id[ans.ids[0]]
                others = [r for r in raised_sorted if r["id"] != btn_blob["id"]]
                cube_blob = others[0] if others else None
                ctx.log(f"StopCube: VLM confirmed button id={btn_blob['id']} ({ans.confidence})")
        else:
            ctx.log(f"StopCube: VLM unavailable/uncertain ({ans.reason}); using geometric button id={btn_blob['id']}")

    ctx.log(
        f"StopCube build: N={target_n} target={target['xy'].round(3).tolist()} "
        f"btn={btn_blob['xy'].round(3).tolist()} press={(btn_blob['top_xy'] + BTN_TOP_OFFSET).round(3).tolist()} "
        f"cube={None if cube_blob is None else cube_blob['xy'].round(3).tolist()} "
        f"margin={margin:.2f} vlm_calls={sheet.calls}"
    )
    return StopCubeField(ctx, target_n, target["xy"], btn_blob, cube_blob, raised_sorted, sheet=sheet)
