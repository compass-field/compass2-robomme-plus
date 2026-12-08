"""Task field for RoboMME-Plus InsertPeg (COMPASS2): grasp the demonstrated end of the demonstrated peg, insert the
other end into the box from the demonstrated side, the way the video does it.

Evidence (tools/insertpeg/ip_video.py, no model call): the video's grasp pose, lift height, and its push line
(start, end, direction u into the box, height, hand yaw). The execution starts from the video's start layout, so the
grasp pose is the pick target, and the push line (corrected for the difference between the execution grasp and the
video grasp) is where the peg goes in. The tighter Plus holes leave millimetres; the expert's own line is the one
known to fit in this scene.

Stages (field state z = (k, m)):
  pick     the policy grasps inside a small workspace around the video grasp point (stage prompt: the trained
           wording); gripper term: a closure away from the grasp point or high is kept open. Transition: fingers
           closed on something low near the grasp point. Ladder (bounded by steps): after `pick_budget` steps or two
           workspace departures without a grasp, the field grasp: the video grasp pose (position and yaw), close, as
           in the video (adaptive W_k; contact primitive).
  lift     field primitive: straight up to the video's lift height (closed).
  turn     field primitive: in place, the hand yaw turns to the video's push yaw (+pi when the execution grasp is
           flipped against the video grasp), in the direction that keeps the wrist joint inside its range.
  carry    field primitive: to the corrected standoff at the approach height.
  descend  field primitive: straight down to the corrected push height; measured-TCP feedback removes the tracking
           offset before the push.
  push     field primitive (degenerate case: empty policy workspace, the field makes the stroke): along u at the
           video's speed, to the video's end plus a margin; the episode ends at the evaluator's insertion. A stalled
           push backs off 2 cm and retries with small offsets (bounded, budgeted).
  Premise checks every step, without model calls: peg still held (finger opening), TCP following the primitive,
  steps left for the remaining stages. Broken premises: lost peg -> pick again around the drop point; no steps
  left for a retry -> push on the best line found so far.
"""
from __future__ import annotations

import numpy as np

from field import Stage, Workspace

OPEN_MIN, LOST_MAX = 0.030, 0.002
HOLD_MAX = 0.025              # finger opening while holding a peg (Plus ~0.009, original ~0.010)
CLOSE_ALONG = 0.010           # a closure counts as the demonstrated end within this distance of the grasp point along
CLOSE_ACROSS = 0.015          #   the peg (toward either end) and this distance across it
CLOSE_Z = 0.04                # ... and below this TCP height
R_PICK = 0.03                 # pick workspace radius around the grasp point
PICK_BUDGET = 160             # policy steps in pick before the field grasp
LIFT_SPEED, CARRY_SPEED, DESCEND_SPEED = 0.006, 0.005, 0.003   # m per step
PUSH_FAST, PUSH_SLOW, SLOW_LAST = 0.002, 0.001, 0.03           # push speeds and the slow final part (m)
PUSH_EXTRA = 0.025            # push this far past the video's end before a retry
STALL_FRAC = 0.3              # push progress below this fraction of the commanded advance over a chunk = stalled
RETRY_OFFSETS = [(0.0, 0.0), (0.0, 0.002), (0.0, -0.002), (0.002, 0.0), (-0.002, 0.0), (0.0, 0.004)]  # (across, z)
Q7_LIMIT = 2.85
ROT_STEP_DEG = 2.0


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def _line(a, b, speed):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / speed)))
    return [a + (b - a) * (i + 1) / n for i in range(n)]


class InsertPegPlusField:
    def __init__(self, ev: dict, ep, instruction: str, policy_prompt: str, log=None, pick_budget: int = PICK_BUDGET,
                 r_pick: float = R_PICK, field_grasp_first: bool = False, push_extra: float = PUSH_EXTRA,
                 shift=(0.0, 0.0), **_):
        self.ev, self.ep, self.instruction, self.prompt = ev, ep, instruction, policy_prompt
        self.log = log or (lambda m: None)
        g = ev["grasp"]
        sh = np.array([shift[0], shift[1], 0.0])
        self.G = np.asarray(g["p"], float) + sh            # video grasp TCP (pick target)
        self.g_yaw = float(g["yaw"])
        P = ev["push"]
        self.u = np.asarray(P["u"], float)
        self.n = np.array([-self.u[1], self.u[0]])
        self.v_start = np.asarray(P["start"], float) + sh[:2]
        self.v_end = np.asarray(P["end"], float) + sh[:2]
        self.v_z, self.v_yaw, self.z_over = float(P["z"]), float(P["yaw"]), float(min(P["z_over"], P["z"] + 0.12))
        self.z_lift = float(max(0.18, ev["lift"]["z"]))
        self.turn_v = float(ev["turn"])
        # direction from the grasp end to the insert end on the table at the video grasp
        c, s = np.cos(-self.turn_v), np.sin(-self.turn_v)
        self.a = np.array([c * self.u[0] - s * self.u[1], s * self.u[0] + c * self.u[1]])
        self.pick_budget, self.r_pick, self.push_extra = pick_budget, r_pick, push_extra
        self.home_quat = ep.home_quat.copy()
        self.k = "pick"
        self._changed = False
        self.plan_kind = None
        self.m = {"stage": "pick", "grasps": [], "field_grasps": 0, "closures_kept_open": 0, "lost": 0, "pushes": [],
                  "retries": 0, "departures": 0, "premise_breaks": [], "steps": {}, "turn": None, "line": None}
        self.pick_steps = 0
        self.stage_t0 = 0
        self.ge = None              # execution grasp TCP
        self.flip = False
        self.retry = 0
        self.bias = np.zeros(3)
        self.push_from = None
        self.lost_n = 0
        self.field_grasp_pending = field_grasp_first
        self._stage_cache = None
        self.target = None          # current corrected push line (start xy, end xy, z, yaw)
        self.peg_shift = np.zeros(3)   # measured displacement of the grasp end since the reset (re-perception)
        self.peg_ref = None            # peg-height pixel centroid around the grasp point at the reset (front depth)

    # ------------------------------------------------------------------ helpers
    def _set(self, k, o, why=""):
        if k != self.k:
            self.m["steps"][self.k] = self.m["steps"].get(self.k, 0) + (o.step - self.stage_t0)
            self.stage_t0 = o.step
            self.log(f"  stage {self.k} -> {k} at step {o.step}{': ' + why if why else ''}")
            self.k = k
            self.m["stage"] = k
            self._changed = True
            self._stage_cache = None

    def _orient(self, yaw_target, o):
        """Point the runtime's orientation term at the current orientation turned about world z to yaw_target."""
        q_now = self.ep.kin.fk_pose(o.q)[1]
        self.ep.home_quat = _qmul(_qz(_wrap(yaw_target - float(o.rpy[2]))), q_now)
        self.ep.restore_orientation = True

    def _left(self, o):
        lim = getattr(self.ep, "step_limit", None) or 10 ** 6
        return lim - o.step

    def _plan(self, name, pts, grip):
        self.plan_kind = name
        return {"name": name, "points": [np.asarray(p, float) for p in pts], "grippers": [grip] * len(pts)}

    def _push_line(self):
        """The video push line moved by the execution grasp's offset along the peg and in height."""
        s_e = float(np.dot(self.ge[:2] - self.G[:2] - self.peg_shift[:2], self.a)) if self.ge is not None else 0.0
        dz = float(self.ge[2] - self.G[2]) if self.ge is not None else 0.0
        off_across, off_z = RETRY_OFFSETS[self.retry % len(RETRY_OFFSETS)]
        start = self.v_start + s_e * self.u + off_across * self.n
        end = self.v_end + s_e * self.u + off_across * self.n
        z = self.v_z + dz + off_z
        yaw = _wrap(self.v_yaw + (np.pi if self.flip else 0.0))
        return start, end, z, yaw, s_e

    # ------------------------------------------------------------------ runtime interface
    def stage(self):
        if self._stage_cache is not None:
            return self._stage_cache
        G = self.G + self.peg_shift
        if self.k == "pick":
            st = Stage("pick", [G[0], G[1], G[2] + 0.05], [0.01, 0.01, 0.02],
                       Workspace(np.array([G[0], G[1], 0.0]), self.r_pick, 0.25), [], prompt=self.prompt, gripper=1.0)
        else:
            p = np.array([G[0], G[1], 0.3])
            st = Stage(self.k, p, [0.01] * 3, Workspace(p, 0.0, -1.0), [], prompt=self.prompt, gripper=-1.0)
        self._stage_cache = st
        return st

    def stage_changed(self):
        c, self._changed = self._changed, False
        return c

    def before_query(self, o):
        if self.k == "pick":
            self.ep.home_quat, self.ep.restore_orientation = self.home_quat.copy(), True
        return []

    def on_decision(self, dec):
        if self.k == "pick" and not dec.get("accept", True) and not dec.get("inside_workspace", True):
            self.m["departures"] += 1

    def _at_grasp_end(self, p):
        d = np.asarray(p[:2]) - self.G[:2] - self.peg_shift[:2]
        return abs(float(np.dot(d, self.a))) <= CLOSE_ALONG and abs(float(np.dot(d, [-self.a[1], self.a[0]]))) <= CLOSE_ACROSS

    def gripper(self, o, cmd):
        if self.k == "pick" and cmd < 0 and self.plan_kind != "field grasp":
            far = not self._at_grasp_end(o.p) or o.p[2] > CLOSE_Z
            if far:
                self.m["closures_kept_open"] += 1
                return 1.0
        return cmd

    def forced_plan(self, o):
        k = self.k
        if k == "pick":
            if self.peg_ref is None and o.step <= 1:
                self.note_reset(o)
            if self.field_grasp_pending:
                self.field_grasp_pending = False
                return self._field_grasp(o)
            self.plan_kind = None
            return None
        if k == "lift":
            self._orient(float(o.rpy[2]), o)
            return self._plan("lift", _line(o.p, [o.p[0], o.p[1], self.z_lift], LIFT_SPEED), -1.0)
        if k == "turn":
            return self._turn(o)
        start, end, z, yaw, _ = self.target
        if k == "carry":
            self._orient(yaw, o)
            return self._plan("carry", _line(o.p, [start[0], start[1], max(self.z_over, z + 0.06)], CARRY_SPEED), -1.0)
        if k == "descend":
            self._orient(yaw, o)
            goal = np.array([start[0], start[1], z]) + self.bias
            pts = _line(o.p, goal, DESCEND_SPEED) + [goal] * 6
            return self._plan("descend", pts, -1.0)
        if k == "push":
            self._orient(yaw, o)
            # the next 8 points along the line from the measured progress
            s_now = float(np.dot(o.p[:2] - start, self.u))
            L = float(np.dot(end - start, self.u)) + self.push_extra
            pts = []
            s = max(s_now, self.push_s if self.push_s is not None else s_now)
            for _ in range(8):
                v = PUSH_SLOW if s > L - self.push_extra - SLOW_LAST else PUSH_FAST
                s = min(L, s + v)
                xy = start + s * self.u
                pts.append(np.array([xy[0], xy[1], z]) + self.bias)
            self.push_s = s
            self.push_cmd = (s_now, s)
            return self._plan("push", pts, -1.0)
        if k == "backoff":
            self._orient(yaw, o)
            back = o.p.copy()
            back[:2] -= 0.02 * self.u
            back[2] = max(o.p[2], z) + 0.004
            return self._plan("backoff", _line(o.p, back, DESCEND_SPEED), -1.0)
        return None

    def _peg_pixels(self, o):
        """Peg-height pixels of the front depth within 5 cm of the grasp point: (centroid xy, count) or None."""
        try:
            from perception import backproject
            if o.depth is None or o.extrinsic is None:
                return None
            w = backproject(np.asarray(o.depth), np.asarray(o.extrinsic, float))
            c = self.G[:2] + self.peg_shift[:2]
            m = np.isfinite(w[..., 2]) & (w[..., 2] > 0.004) & (w[..., 2] < 0.035) & \
                (np.linalg.norm(w[..., :2] - c, axis=-1) < 0.05)
            return (w[m][:, :2].mean(0), int(m.sum())) if m.sum() >= 15 else None
        except Exception:          # noqa: BLE001
            return None

    def note_reset(self, o):
        self.peg_ref = self._peg_pixels(o)

    def _reperceive(self, o):
        """Before a repeated field grasp: has the grasp end been pushed? (front depth, arm raised)"""
        now = self._peg_pixels(o)
        if now is None or self.peg_ref is None or now[1] < 0.5 * self.peg_ref[1]:
            self.log(f"  step {o.step}: re-perception: grasp end not clearly visible, grasp pose kept")
            return
        d = now[0] - self.peg_ref[0]
        if 0.004 < np.linalg.norm(d) < 0.05:
            self.peg_shift[:2] += d
            self.peg_ref = (now[0], now[1])
            self._stage_cache = None
            self.m["premise_breaks"].append({"step": o.step, "premise": "grasp end in place", "shift": np.round(d, 4).tolist()})
            self.log(f"  step {o.step}: re-perception: the grasp end moved by ({d[0]:+.3f},{d[1]:+.3f}) m; grasp follows it")

    def _field_grasp(self, o):
        """Field grasp at the video grasp pose (contact primitive of the adaptive ladder); a repeated one first
        re-perceives the grasp end (it may have been pushed) instead of repeating the identical attempt."""
        self.m["field_grasps"] += 1
        if self.m["field_grasps"] > 1 or self.pick_steps > 0:
            self._reperceive(o)
        self._orient(self.g_yaw, o)
        G = self.G + self.peg_shift
        above = np.array([G[0], G[1], G[2] + 0.06])
        pts = _line(o.p, [o.p[0], o.p[1], max(o.p[2], G[2] + 0.06)], LIFT_SPEED) + _line(
            [o.p[0], o.p[1], max(o.p[2], G[2] + 0.06)], above, CARRY_SPEED)
        pts += [above] * 12 + _line(above, G, DESCEND_SPEED) + [G] * 4
        gr = [1.0] * len(pts) + [-1.0] * 12
        pts += [G] * 12
        self.plan_kind = "field grasp"
        self.log(f"  step {o.step}: field grasp at the video grasp pose ({G[0]:+.3f},{G[1]:+.3f},{G[2]:.3f}) yaw {self.g_yaw:+.2f}")
        return {"name": "field grasp: closes the gripper at the video grasp pose", "points": pts, "grippers": gr}

    def _turn(self, o):
        start, end, z, yaw, _ = self.target
        d = float(_wrap(yaw - float(o.rpy[2])))
        if abs(d) < np.deg2rad(1.0):
            self.plan_kind = None
            self._set("carry", o, f"yaw {np.degrees(float(o.rpy[2])):+.1f} deg")
            return self.forced_plan(o)
        # direction: the one that keeps the wrist joint inside its range (q7 moves opposite to the yaw)
        q7 = float(o.q[6])
        alt = d - np.sign(d) * 2 * np.pi
        cand = [x for x in (d, alt) if abs(q7 - x) < Q7_LIMIT] or [d]
        dd = min(cand, key=abs)
        step = np.sign(dd) * min(abs(dd), np.deg2rad(60.0))
        self._orient(float(o.rpy[2]) + step, o)
        n = int(np.ceil(abs(np.degrees(step)) / ROT_STEP_DEG)) + 2
        self.m["turn"] = {"from": float(o.rpy[2]), "to": yaw, "delta": float(dd)}
        return self._plan("turn", [o.p.copy()] * n, -1.0)

    def update(self, o):
        ev = []
        k = self.k
        held = LOST_MAX < o.finger < HOLD_MAX
        if k == "pick":
            self.pick_steps += 1
            closed = o.cmd_gripper < 0 and o.finger < OPEN_MIN
            near = self._at_grasp_end(o.p) and o.p[2] < CLOSE_Z
            if closed and held and near and self.lost_n == 0:
                self.ge = o.p.copy()
                gyaw = float(o.rpy[2])
                self.flip = abs(_wrap(gyaw - self.g_yaw)) > np.pi / 2
                who = "field" if self.plan_kind == "field grasp" else "policy"
                self.m["grasps"].append({"step": o.step, "p": np.round(o.p, 4).tolist(), "yaw": gyaw, "by": who,
                                         "flip": self.flip})
                start, end, z, yaw, s_e = self._push_line()
                self.target = (start, end, z, yaw, s_e)
                self.m["line"] = {"start": np.round(start, 4).tolist(), "end": np.round(end, 4).tolist(),
                                  "z": round(z, 4), "yaw": round(float(yaw), 3), "along_offset": round(s_e, 4)}
                ev.append(f"grasp by the {who} at ({o.p[0]:+.3f},{o.p[1]:+.3f},{o.p[2]:.3f}) yaw {gyaw:+.2f}"
                          f"{' (flipped)' if self.flip else ''}; push line z {z:.3f} along offset {s_e * 1000:+.1f} mm")
                self._set("lift", o, "grasped")
                return ev
            if closed and o.finger <= LOST_MAX and o.cmd_gripper < 0:
                self.lost_n += 1
            else:
                self.lost_n = 0
            if self.plan_kind != "field grasp" and self.pick_steps > self.pick_budget and self.m["field_grasps"] < 3:
                ev.append(f"pick ladder: field grasp after {self.pick_steps} policy steps")
                self.pick_steps = self.pick_budget - 60      # another field grasp 60 steps later if this one fails
                self.field_grasp_pending = True
                self._changed = True
            return ev
        # carrying: the peg must stay in the fingers
        if not held and o.finger <= LOST_MAX:
            self.lost_n += 1
            if self.lost_n >= 5:
                self.m["lost"] += 1
                self.m["premise_breaks"].append({"step": o.step, "premise": "peg held", "stage": k})
                ev.append("premise break: the peg is no longer in the fingers -> pick again")
                self.lost_n = 0
                self.pick_steps = 0
                self.field_grasp_pending = False
                self.plan_kind = None
                self._set("pick", o, "peg lost")
            return ev
        self.lost_n = 0
        return ev

    def plan_done(self, o):
        """Called by the wrapper when a primitive's plan has been executed (see InsertPegPlusTask)."""
        k = self.k
        if k == "lift" and o.p[2] > self.z_lift - 0.02:
            self._set("turn", o)
        elif k == "lift":
            self._set("turn", o, "lift short of the video height")
        elif k == "carry":
            self._descend_fix = 0
            self._set("descend", o)
        elif k == "descend":
            start, end, z, yaw, _ = self.target
            goal = np.array([start[0], start[1], z])
            err = goal - o.p
            if np.abs(err).max() > 0.001 and np.abs(self.bias).max() < 0.01 and self._descend_fix < 2:
                self._descend_fix += 1
                self.bias = np.clip(self.bias + err, -0.01, 0.01)
            else:
                self.m["pushes"].append({"step": o.step, "retry": self.retry, "start_err_mm": np.round(err * 1000, 1).tolist()})
                self.push_s = None
                self._set("push", o)
        elif k == "push":
            s0, s1 = self.push_cmd
            start, end, z, yaw, _ = self.target
            s_now = float(np.dot(o.p[:2] - start, self.u))
            L = float(np.dot(end - start, self.u)) + self.push_extra
            stalled = (s1 - s0) > 0.004 and (s_now - s0) < STALL_FRAC * (s1 - s0)
            if stalled or s1 >= L - 1e-4:
                why = "stalled" if stalled else "end of the push without insertion"
                self.m["pushes"][-1].update(end_step=o.step, reached=round(s_now, 4), why=why)
                self._set("backoff", o, why)
        elif k == "backoff":
            # one more try with the next offset, if the steps left allow a descent and a push
            self.retry += 1
            self.m["retries"] = self.retry
            need = 40 + int((np.linalg.norm(self.v_end - self.v_start) + self.push_extra) / PUSH_FAST)
            if self._left(o) < need:
                self.retry = 0           # not enough steps for a new offset: the plain line again
            start, end, z, yaw, s_e = self._push_line()
            self.target = (start, end, z, yaw, s_e)
            self._descend_fix = 0
            self._set("descend", o, f"retry {self.retry} offset {RETRY_OFFSETS[self.retry % len(RETRY_OFFSETS)]}")

    def ledger(self):
        return dict(self.m, evidence={k: self.ev.get(k) for k in ("grasp", "push", "side", "turn")})


class InsertPegPlusTask:
    """Runtime adapter: calls plan_done once a field primitive has been executed (the plan queue ran empty)."""

    def __init__(self, field: InsertPegPlusField):
        self.f = field
        self._pending = False
        field._descend_fix = 0
        field.push_s = None
        field.push_cmd = (0.0, 0.0)

    def __getattr__(self, name):
        return getattr(self.__dict__["f"], name)

    def stage(self):
        return self.f.stage()

    def stage_changed(self):
        return self.f.stage_changed()

    def before_query(self, o):
        return self.f.before_query(o)

    def gripper(self, o, cmd):
        return self.f.gripper(o, cmd)

    def on_decision(self, dec):
        return self.f.on_decision(dec)

    def update(self, o):
        return self.f.update(o)

    def forced_plan(self, o):
        # forced_plan is asked only when the previous plan is empty: a primitive just finished
        if self._pending:
            self._pending = False
            self.f.plan_done(o)
        p = self.f.forced_plan(o)
        if p is not None and self.f.k != "pick":
            self._pending = True
        elif p is not None and self.f.plan_kind == "field grasp":
            self._pending = False
        return p

    def ledger(self):
        return self.f.ledger()
