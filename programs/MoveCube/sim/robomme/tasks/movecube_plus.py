"""Task field for RoboMME-Plus MoveCube: move the cube to the target with the tool and method of the video.

Compiled decision (tools/movecube/plus_compile.py, one model call): the method (hook, poke, scoop, ball, cue) and,
for a hand tool, which tool of the execution layout; the evidence tool supplies both layouts read from RGB-D and
the demonstration's measurements (ball drop height, cue stroke, cube travel) on this seed.

Stages (field.Stage / field.ChannelStage, run by runtime.run_episode with the chunk test of Eq. 3):
  reach   (policy)  goal above the grasp point of the demonstrated object (ball / cue grip / tool handle), policy
                    workspace W_k = a cylinder around it, bumps on the cube and every other object; the policy
                    descends and closes the gripper itself. If it has not grasped after `reach_patience` steps in the
                    stage the hand-over goal is lowered to just above the grasp pose (the policy still closes).
  then one chain of channel stages per method. A channel stage's potential is high everywhere except along one
  path (empty workspace, progress tolerance), so the field guides the whole stage; a policy chunk is accepted
  only if it follows the path. The gripper term keeps the held object.
    ball : carry (lift, over the release point on the ramp, down; the gripper turns across the slope)
           -> release (hold, gripper term opens) -> retreat (up) -> watch
    cue  : aim (arc about the pivot until the stick points at the cube; the gripper turns with the cue)
           -> settle -> stroke (one fast straight stroke along the stick) -> watch
    poke : lift -> align (tip behind the cube on the cube-target line) -> push (slow, cube tracked; re-aligned
           when it drifts off the line) -> retreat -> watch
    hook : lift -> align (bar beyond the cube, shaft pointing away from the target) -> drag (slow, cube tracked)
           -> retreat -> watch
    scoop: lift -> under (pan edge at the cube, low) -> scoop (push the pan under the cube) -> carry (lift, over the
           target) -> tip (tilt) -> watch   [least tested]
Ball and cue allow a second trial: when the scene resets (the arm is back at its start pose in one step), the
field measures where the cube stopped in trial 1, corrects the release height / stroke and starts again at reach.

Ledger: per stage the steps, the chunks the policy had accepted and the field's corrections, and who finished it
(the actor whose action ran last before the transition).
Observations: front RGB-D + calibration (plus_scene), TCP pose, finger opening. No simulator state.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from field import Bump, ChannelStage, Stage, Workspace, _qmul, _yaw_quat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "movecube"))
from plus_scene import ball_xyz, cube_xy, masks, ramp_z, stick_line  # noqa: E402

OPEN_MIN = 0.035
TCP_BALL = 0.002          # TCP above the ball centre while held (exec demonstration: TCP 0.024, ball centre 0.0217)
CUBE_HALF = 0.02
HOLD = {"ball": (0.010, 0.032), "cue": (0.008, 0.024), "hook": (0.007, 0.024), "poke": (0.007, 0.024),
        "scoop": (0.007, 0.024)}
BASE_XY = np.array([-0.615, 0.0])
REACH_R = (0.12, 0.80)
CUT_M_PER_DEG = 0.008 / 12.0
BALL_EXP = 1.0             # cube travel ~ drop^BALL_EXP within one layout (trial-2 correction)
BALL_MAP = 3.45            # video -> execution mapping exponent, from the ball demo (video 0.0356 -> 0.175 m; its execution,
                           # ball resting on the ramp, measured centre drop 0.0653 -> 0.209 m)    # TCP distance from the robot base that IK handles comfortably at table height


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def ang(v):
    return math.atan2(v[1], v[0])


def bump_at(name, xy, half_xy, z=0.02, half_z=0.07):
    return Bump(name, np.array([xy[0], xy[1], z]), np.array([half_xy, half_xy, half_z]))


class MoveCubePlusField:
    def __init__(self, compiled, ev, instruction, kin, obs0, log=print, step_limit=None, trace=None, **opts):
        self.method = compiled["method"]
        self.ev, self.sc = ev, ev["exec_scene"]
        self.instruction = instruction
        self.kin, self.log, self.trace = kin, log, trace
        self.step_limit = step_limit
        self.opts = dict(reach_patience=140, push_speed=0.0015, drag_speed=0.002, carry_speed=0.012, aim_deg_step=1.0,
                         stroke_k=None, max_replans=3)
        self.opts.update(opts)
        self.tool = None
        if self.method in ("hook", "poke", "scoop"):
            k = compiled.get("exec_tool_index")
            self.tool = self.sc["tools"][k] if k is not None and k < len(self.sc["tools"]) else None
        self.cube0 = np.asarray(self.sc["cube"][:2], dtype=float) if self.sc["cube"] else None
        self.sc0 = copy.deepcopy(self.sc)         # the reset layout (restored when the simulator starts trial 2)
        self.tool0 = copy.deepcopy(self.tool)
        self.target = np.asarray(self.sc["target"], dtype=float) if self.sc["target"] else None
        self.trial = 1
        self.hist, self.events = [], []
        self._stage, self._changed = None, False
        self.home_p = obs0.p.copy()
        self.home_quat = kin.fk_pose(obs0.q)[1].copy()
        self.prev_p = obs0.p.copy()
        self._q_now, self._yaw_now = obs0.q.copy(), float(obs0.rpy[2])
        self._cs = 0
        self.grasp = None            # (TCP, yaw, quat) at the grasp
        self.cube_seen = None        # last cube position seen (for trial corrections / tracking)
        self.cube_track = []
        self.trial_log = []
        self.calib = self._calibrate()
        self.n_replans = 0
        self._grip_override = None
        self._closed_on = 0
        self._chain = []
        self.done = False
        self._enter_reach()

    # ------------------------------------------------------------------------------------------------------
    # calibration from the demonstration (this seed's video)
    # ------------------------------------------------------------------------------------------------------
    def _calibrate(self):
        ev, c = self.ev, {}
        D_e = ev.get("exec_cube_target_dist")
        c["D_e"] = D_e
        if self.method == "ball":
            b = ev.get("ball") or {}
            drop_v, D_v = b.get("drop"), ev.get("cube_travel")
            if drop_v and D_v and D_e:
                # video -> execution layout: drop_e = drop_v (D_e / D_v)^BALL_MAP. Within one layout the cube travel
                # grows as drop^BALL_EXP (our two ball trials on one layout: 0.048 -> 0.189 m, 0.061 -> 0.228 m).
                c["drop"] = float(drop_v * (D_e / D_v) ** BALL_MAP)
                c["source"] = f"video drop {drop_v:.4f} for cube travel {D_v:.3f} -> drop x ({D_e:.3f}/{D_v:.3f})^{BALL_MAP}"
            else:
                c["drop"] = 0.045
                c["source"] = "default drop (video measurement missing)"
            # cut: a hit right of the cube centre (seen down the slope) sends the cube left. The demonstration of the
            # training episode with the ball (exec part) released 8 mm right of the cube line for a target 12 deg left
            # of the slope: CUT_M_PER_DEG metres per degree.
            c["offset"] = 0.0
            rp = self.sc.get("ramp")
            if rp and self.target is not None and self.cube0 is not None:
                phi = math.degrees(wrap(ang(self.target - self.cube0) - ang(np.asarray(rp["down"]))))
                c["cut_deg"] = round(phi, 1)
                c["offset"] = float(np.clip(-CUT_M_PER_DEG * phi, -0.015, 0.015))
        if self.method == "cue":
            cv = ev.get("cue") or {}
            st = cv.get("stroke")
            dcue = ev["demo_scene"].get("cue") or {}
            k = None
            if st and cv.get("pivot") and dcue.get("tip_xy") and ev.get("cube_travel"):
                front_v = float(np.linalg.norm(np.asarray(dcue["tip_xy"]) - np.asarray(cv["pivot"])))
                gap_v = cv["pivot_cube_dist"] - CUBE_HALF - front_v
                x_v = st["length"] - gap_v
                D_v = ev["cube_travel"]
                if x_v > 0.01 and D_v > x_v:
                    k = (D_v - x_v) / x_v ** 2
                    c["source"] = f"video stroke {st['length']:.3f}, gap {gap_v:.3f}, overtravel {x_v:.3f}, cube travel {D_v:.3f}"
            if k is None:
                k = 200.0
                c["source"] = "default stroke law"
            c["k"] = float(self.opts["stroke_k"] or k)
            c["aim_shift"] = 0.0
        return c

    # ------------------------------------------------------------------------------------------------------
    # runtime interface
    # ------------------------------------------------------------------------------------------------------
    def stage(self):
        return self._stage

    def stage_changed(self):
        ch, self._changed = self._changed, False
        return ch

    def _set(self, st, why=""):
        if self._stage is not None and self.hist:
            self.hist[-1]["end"] = self._step
        self._stage = st
        self._changed = True
        self.hist.append({"stage": st.name, "trial": self.trial, "start": self._step, "end": None, "policy_chunks": 0,
                          "field_chunks": 0, "last": None, "why": why})
        self.log(f"  step {self._step}: stage {st.name} (trial {self.trial}){' - ' + why if why else ''}")

    _step = 0

    def on_decision(self, dec):
        if not self.hist:
            return
        h = self.hist[-1]
        if dec["accept"]:
            h["policy_chunks"] += 1
            h["last"] = "policy"
        else:
            h["field_chunks"] += 1
            h["last"] = "field"

    def gripper(self, o, g):
        if self._grip_override is not None:
            return self._grip_override
        return g

    def before_query(self, o):
        return []

    def ledger(self):
        out = []
        for h in self.hist:
            h = dict(h)
            h["finished_by"] = h["last"] if h["end"] is not None else None
            out.append(h)
        return {"method": self.method, "trials": self.trial, "stages": out, "calibration": self.calib,
                "trial_log": self.trial_log, "events": self.events[-50:],
                "cube_last": None if self.cube_seen is None else np.round(self.cube_seen, 4).tolist(),
                "cube_track": self.cube_track[-40:]}

    # ------------------------------------------------------------------------------------------------------
    def _quat_yaw(self, yaw):
        """Top-down gripper orientation at `yaw` (base frame)."""
        return _qmul(_yaw_quat(yaw), self.home_quat)

    def _bumps(self, skip_xy=None, skip_r=0.07):
        """Bumps on the cube and every object other than the one being grasped."""
        out = []
        if self.cube_seen is not None or self.cube0 is not None:
            c = self.cube_seen if self.cube_seen is not None else self.cube0
            out.append(bump_at("cube", c, CUBE_HALF + 0.025, 0.02, 0.06))
        objs = []
        if self.sc["ball"] is not None:
            objs.append(("ball", self.sc["ball"]["xyz"][:2]))
        if self.sc["cue"] is not None:
            objs.append(("cue grip", self.sc["cue"]["grip_xy"]))
        for k, t in enumerate(self.sc["tools"]):
            objs.append((f"T{k} handle", t["handle_xy"]))
            objs.append((f"T{k} head", t["tip_xy"]))
        for name, xy in objs:
            if skip_xy is not None and np.linalg.norm(np.asarray(xy) - skip_xy) < skip_r:
                continue
            out.append(bump_at(name, xy, 0.035, 0.03, 0.06))
        return out

    def _grasp_spec(self):
        """Grasp point (TCP), hand-over height and gripper yaw of the demonstrated object."""
        if self.method == "ball":
            b = self.sc["ball"]
            p = np.array([b["xyz"][0], b["xyz"][1], b["xyz"][2] + TCP_BALL])
            return p, None
        if self.method == "cue":
            cu = self.sc["cue"]
            p = np.array([cu["grip_xy"][0], cu["grip_xy"][1], cu["grip_top"] - 0.022])
            return p, math.radians(cu["yaw_deg"])
        t = self.tool
        p = np.array([t["handle_xy"][0], t["handle_xy"][1], max(0.013, t["handle_top"] - 0.014)])
        return p, math.radians(t["yaw_deg"])

    def _enter_reach(self, why=""):
        if self.method in ("hook", "poke", "scoop") and self.tool is None:
            self.log("  the demonstrated tool was not found in the execution layout: reach the cube's side only")
            self.tool = {"handle_xy": list(self.cube0 + [0.1, 0]), "handle_top": 0.03, "yaw_deg": 0.0, "dir": [1, 0],
                         "tip_xy": list(self.cube0), "head": None}
        gp, axis = self._grasp_spec()
        self.grasp_point = gp
        self.reach_level = 0
        self.reach_steps = 0
        st = self._reach_stage()
        self._set(st, why or "policy grasps the " + ("ball" if self.method == "ball" else "cue grip" if self.method == "cue" else f"{self.method} handle"))

    def _reach_stage(self):
        gp = self.grasp_point
        hz = 0.05 if self.reach_level == 0 else 0.012
        goal = gp + [0, 0, hz]
        bumps = self._bumps(skip_xy=gp[:2])
        if self.method == "cue":
            # the raised grip turns the cue at a touch: approach it from above only. A bump on the grip below its top
            # keeps chunks from sweeping in from the side; inside the narrow workspace above it the policy descends.
            top = float(self.sc["cue"]["grip_top"])
            bumps.append(Bump("cue grip", np.array([gp[0], gp[1], top / 2]), np.array([0.05, 0.05, top / 2 + 0.012])))
            # floor just above the stick: the policy slides its open fingers down along the grip before closing
            ws = Workspace(np.array([gp[0], gp[1], gp[2]]), 0.022, gp[2] + 0.15, guard=0.0, z_min=0.045)
            goal = gp + [0, 0, 0.05 if self.reach_level == 0 else 0.015]
        else:
            ws = Workspace(np.array([gp[0], gp[1], gp[2]]), 0.035, gp[2] + 0.13, guard=0.5)
        st = Stage("reach", goal, np.array([0.015, 0.015, 0.03]), ws, bumps=bumps, prompt=self.instruction, gripper=1.0)
        _, axis = self._grasp_spec()
        if axis is not None:
            # gripper yaw parallel to the handle / grip axis (as in the demonstrations), the one nearer the start yaw
            cands = [wrap(axis), wrap(axis + np.pi)]
            st.quat = self._quat_yaw(min(cands, key=abs))
        return st

    # ------------------------------------------------------------------------------------------------------
    def update(self, o):
        self._step = o.step
        new = []
        self._q_now, self._yaw_now = o.q.copy(), float(o.rpy[2])
        # trial reset: the arm is back at its start pose in one step
        if self.prev_p is not None and np.linalg.norm(o.p - self.home_p) < 0.03 and np.linalg.norm(o.p - self.prev_p) > 0.05:
            new += self._new_trial(o)
            self.prev_p = o.p.copy()
            self.events += [{"step": o.step, "event": e} for e in new]
            return new
        self.prev_p = o.p.copy()
        name = self._stage.name
        fn = getattr(self, "_up_" + name, None)
        if fn is not None:
            r = fn(o)
            if r:
                new += r
        if self._changed and not new:
            new.append(f"stage {self._stage.name}")      # makes the runtime drop the rest of the old stage's chunk
        self.events += [{"step": o.step, "event": e} for e in new]
        return new

    # -- reach -----------------------------------------------------------------------------------------------
    def _up_reach(self, o):
        self.reach_steps += 1
        self._cs = self._cs + 1 if o.cmd_gripper < 0 else 0
        lo, hi = HOLD[self.method]
        gp = self.grasp_point
        z_lo = 0.035 if self.method == "cue" else gp[2] - 0.035      # the cue grip can be held anywhere along its height
        near = np.linalg.norm(o.p[:2] - gp[:2]) < 0.04 and z_lo < o.p[2] < gp[2] + 0.035
        if o.cmd_gripper < 0 and lo <= o.finger <= hi and near:
            self._closed_on += 1
        else:
            self._closed_on = 0
        if self._grip_override == 1.0:
            if o.finger > OPEN_MIN:
                self._grip_override = None
            return None
        if self._cs > 6 and o.finger < lo:
            self._grip_override = 1.0                # closed on nothing: the gripper term opens it again
            return ["closed on nothing: gripper term opens"] + self._regrasp_point(o)
        if self._cs > 6 and not near and o.finger < OPEN_MIN:
            self._grip_override = 1.0
            return [f"closed away from the grasp point ({np.round(o.p, 3).tolist()}): gripper term opens"] + self._regrasp_point(o)
        if self.method in ("ball", "cue") and self.reach_steps % 30 == 0 and o.cmd_gripper > 0:
            ev = self._regrasp_point(o)            # premise: the object is still where the reach goal assumes
            if ev:
                return ev
        if self._closed_on >= 5:
            q = self.kin.fk_pose(o.q)[1]
            self.grasp = {"p": o.p.copy(), "yaw": float(o.rpy[2]), "quat": q.copy(), "finger": o.finger, "step": o.step}
            self._grip_override = -1.0               # the gripper term keeps the object held from now on
            self._closed_on = 0
            ev = [f"grasped by the policy at {np.round(o.p, 3).tolist()} yaw {math.degrees(o.rpy[2]):.0f} finger {o.finger:.4f}"]
            if self.method in ("hook", "poke", "scoop"):
                ev += self._measure_tool(o)
            self._start_chain(o)
            return ev
        if self.reach_level == 0 and self.reach_steps > self.opts["reach_patience"]:
            self.reach_level = 1
            self._stage = self._reach_stage()
            self._changed = True
            return ["no grasp yet: hand-over goal lowered to the grasp pose"]
        return None

    def _measure_tool(self, o):
        """Premise check at the grasp: the tool may have turned about the grasp point while the fingers closed.
        The head is found again (salmon blob at the same distance from the TCP) and the tool turned to match."""
        t = self.tool
        if not t.get("head"):
            return []
        m, W = masks(o.rgb, o.depth, o.extrinsic)
        from plus_scene import _blobs
        p = o.p[:2]
        h0 = np.asarray(t["head"]["centre"][:2])
        r0 = float(np.linalg.norm(h0 - p))
        best = None
        for b in _blobs(m["salmon"], W, 3):
            err = abs(float(np.linalg.norm(b["xy"] - p)) - r0)
            if err < 0.04 and (best is None or err < best[0]):
                best = (err, b)
        if best is None:
            return ["tool head not found after the grasp; tool pose kept"]
        h1 = best[1]["xy"]
        dth = wrap(ang(h1 - p) - ang(h0 - p))
        if abs(dth) < math.radians(4):
            return [f"tool pose confirmed after the grasp (head {math.degrees(dth):+.1f} deg)"]
        R = lambda X: (p + rot(np.asarray(X[:2]) - p, dth)).tolist()
        t = dict(t, handle_xy=R(t["handle_xy"]), tip_xy=R(t["tip_xy"]), dir=rot(np.asarray(t["dir"]), dth).tolist(),
                 yaw_deg=t["yaw_deg"] + math.degrees(dth))
        t["head"] = dict(t["head"], centre=R(t["head"]["centre"]) + [t["head"]["centre"][2]])
        self.tool = t
        return [f"the tool turned {math.degrees(dth):+.1f} deg about the grasp while the fingers closed; tool pose updated"]

    def _regrasp_point(self, o):
        """Premise check after a failed closure: re-read the object (it may have been pushed) and move the reach goal."""
        old = self.grasp_point.copy()
        self._refresh_scene(o)
        gp, _ = self._grasp_spec()
        if np.linalg.norm(gp - old) > 0.01:
            self.grasp_point = gp
            self._stage = self._reach_stage()
            self._changed = True
            return [f"object re-read: grasp point {np.round(old, 3).tolist()} -> {np.round(gp, 3).tolist()}"]
        return []

    # -- chains ------------------------------------------------------------------------------------------------
    def _start_chain(self, o):
        m = self.method
        if m == "ball":
            self._chain = self._ball_chain(o)
        elif m == "cue":
            self._chain = self._cue_chain(o)
        elif m == "poke":
            self._chain = self._poke_chain(o)
        elif m == "hook":
            self._chain = self._hook_chain(o)
        else:
            self._chain = self._scoop_chain(o)
        self._next()

    def _next(self, why=""):
        if not self._chain:
            self._set(self._watch_stage(), "hold and watch")
            return
        st = self._chain.pop(0)
        if callable(st):
            st = st()
        self._set(st, why or getattr(st, "why", ""))

    def _reached(self, o, tol):
        """End of the current channel stage: within `tol` of its end, or stalled (no progress for 40 steps) within
        3 cm of it, e.g. a held tool resting on the table before the lowered TCP reaches its goal."""
        st = self._stage
        if st.done(o.p, tol=tol):
            return True
        s, d, _ = st.project(o.p)
        h = getattr(self, "_prog", None)
        if h is None or h[0] is not st:
            self._prog = [st, s, o.step]
            return False
        if s > h[1] + 0.002:
            h[1], h[2] = s, o.step
        elif o.step - h[2] > 40 and st.L - s < 0.03 and d < 0.03:
            self.log(f"  step {o.step}: {st.name} stalled {st.L - s:.3f} m before its end; taken as reached")
            return True
        return False

    def _hold_stage(self, name, p, gripper=-1.0, quat=None):
        st = Stage(name, p, np.full(3, 0.01), Workspace(np.asarray(p), -1.0, -1.0), bumps=[], prompt=self.instruction, gripper=gripper)
        st.quat = quat if quat is not None else self.kin.fk_pose(self._q_now)[1].copy()     # hold the current orientation
        return st

    def _watch_stage(self):
        o_p = self.prev_p if self.prev_p is not None else self.grasp["p"]
        return self._hold_stage("watch", o_p, gripper=self._grip_override if self._grip_override is not None else 1.0)

    def _channel(self, name, pts, yaws=None, speed=0.006, gripper=-1.0, why=""):
        g = self.grasp
        st = ChannelStage(name, pts, yaws=yaws, quat0=g["quat"] if yaws is not None else None, yaw0=g["yaw"], speed=speed,
                          gripper=gripper, prompt=self.instruction)
        if yaws is None:
            st.quat = g["quat"]                       # keep the grasp orientation
        st.why = why
        return st

    def _ik_chain_ok(self, pts, yaws, seed, max_jump=0.35):
        """IK along a sequence of TCP points with the solution of each point seeding the next; False when a point has
        no solution or two neighbouring solutions differ by more than max_jump rad in a joint (an IK branch change
        that would swing the held tool). The first point may be far from the seed (the transit before it)."""
        q = seed
        self._ik_soft = None
        for k, (p, yaw) in enumerate(zip(pts, yaws)):
            quat = _qmul(_yaw_quat(yaw - self.grasp["yaw"]), self.grasp["quat"])
            sol = self.kin.ik(np.asarray(p, dtype=float), quat, q)
            high = p[2] >= 0.15                     # well above the objects: an IK branch change there is tolerated
            if sol is None:
                if high:
                    self._ik_soft = self._ik_soft or f"no IK high at {np.round(p, 3).tolist()}"
                    continue
                self._ik_why = f"no IK at point {k}/{len(pts)} {np.round(p, 3).tolist()}"
                return False
            jump = float(np.max(np.abs(np.asarray(sol) - np.asarray(q))))
            if jump > max_jump:
                if not high:
                    self._ik_why = f"joint jump {jump:.2f} rad at point {k}/{len(pts)} {np.round(p, 3).tolist()}"
                    return False
                self._ik_soft = self._ik_soft or f"jump {jump:.1f} high at {np.round(p, 3).tolist()}"
            q = sol
        return True

    def _ik_ok(self, p, yaw, seed):
        return self.kin.ik(p, _qmul(_yaw_quat(yaw - self.grasp["yaw"]), self.grasp["quat"]), seed) is not None

    def _track_cube(self, o, radius=0.12):
        m, W = masks(o.rgb, o.depth, o.extrinsic)
        ref = self.cube_seen if self.cube_seen is not None else self.cube0
        c = cube_xy(m, W, near=ref, radius=radius)
        if c is not None and c[2] < 0.06:
            self.cube_seen = c[:2].copy()
            self.cube_track.append((o.step, self.cube_seen.round(4).tolist()))
            return self.cube_seen
        return None

    # -- ball ----------------------------------------------------------------------------------------------------
    def _release_point(self):
        rp, b = self.sc["ramp"], self.sc["ball"]
        r = b["radius"]
        C = self.cube0
        down, lat = np.asarray(rp["down"]), np.asarray(rp["lat"])
        th = math.radians(rp["grade_deg"])
        drop = float(np.clip(self.calib["drop"], 0.012, rp["top_z"] - 0.012))
        hc = drop + r                                    # ball-centre height at the release
        line0 = C + lat * self.calib.get("offset", 0.0)
        z0 = ramp_z(rp, line0)                           # plane height at the cube (negative beyond the toe)
        s = (hc - r / math.cos(th) - 0.001 - z0) / math.tan(th)
        xy = line0 - s * down
        # stay on the ramp: between toe and top, inside its width
        t = (xy - np.asarray(rp["toe_xy"])) @ lat
        half = rp["width"] / 2 - r - 0.01
        if abs(t) > half:
            xy = xy - lat * (abs(t) - half) * np.sign(t)
        zc = ramp_z(rp, xy) + r / math.cos(th) + 0.001     # the ball rests on the ramp when let go (as demonstrated)
        self.calib["release"] = {"xy": np.round(xy, 4).tolist(), "centre_z": round(zc, 4), "drop": round(zc - r, 4), "trial": self.trial}
        return np.array([xy[0], xy[1], zc]), down          # ball-centre release point (the TCP is placed from it)

    def _ball_offset(self):
        """Ball centre minus TCP while held, measured from the front RGB-D during the carry (median); the
        demonstration's in-hand offset is not assumed for the policy's grasp."""
        obs = getattr(self, "_ball_offs", [])
        if len(obs) >= 3:
            off = np.median(np.array(obs), 0)
            if np.linalg.norm(off[:2]) < 0.03 and -0.03 < off[2] < 0.015:
                return off, f"measured ({len(obs)} views)"
        return np.array([0.0, 0.0, -TCP_BALL]), "default"

    def _ball_chain(self, o):
        g = self.grasp["p"]
        Rb, down = self._release_point()
        self._Rb = Rb
        R = Rb + [0.0, 0.0, TCP_BALL]
        zc = max(float(R[2]) + 0.08, 0.16)
        yaw_g = self.grasp["yaw"]
        cands = [wrap(ang(down)), wrap(ang(down) + np.pi)]           # fingers across the slope
        yaw_r = yaw_g + min((wrap(c - yaw_g) for c in cands), key=abs)
        zc = max(zc, 0.22)                         # carried high over the ramp, as demonstrated (~0.24)
        self._ball_offs = []
        self._yaw_r = yaw_r
        pts = [g, [g[0], g[1], zc], [R[0], R[1], zc]]
        yaws = [yaw_g, yaw_g, yaw_r]
        sp = [self.opts["carry_speed"]] * 3
        self.log(f"  ball: release (ball centre) at {np.round(Rb, 3).tolist()} (ball-centre drop {self.calib['release']['drop']:.3f}; "
                 f"{self.calib.get('source')}), yaw {math.degrees(yaw_r):.0f}")
        return [self._channel("carry", pts, yaws, sp, -1.0, "carry the ball over the ramp"),
                lambda: self._lower_stage()]

    def _lower_stage(self):
        """Lower the held ball onto the ramp: the TCP target is the ball-centre release point minus the measured
        in-hand offset, slowing to 3 mm per step at the end (the demonstration descends at ~5 mm per step)."""
        off, how = self._ball_offset()
        R = self._Rb - off
        # the fingertips must stay clear of the slope when they open (a ball held high in the fingers puts them low)
        rp = self.sc["ramp"]
        z_min = ramp_z(rp, R[:2]) + self.opts.get("finger_clearance", 0.015)
        if R[2] < z_min:
            self.log(f"  release TCP raised {z_min - R[2]:.4f} m to keep the fingertips clear of the ramp")
            R = np.array([R[0], R[1], z_min])
        if self.opts.get("diag_release_tcp") is not None and self.trial == 1:
            R = np.asarray(self.opts["diag_release_tcp"], dtype=float)
        cur = self.prev_p.copy()
        self._R_tcp = R
        self.log(f"  ball in hand: centre - TCP {np.round(off, 4).tolist()} ({how}); release TCP {np.round(R, 4).tolist()}")
        self.calib["release"]["ball_offset"] = np.round(off, 4).tolist()
        self._chain.insert(0, lambda: self._release_stage(R, self._yaw_r))
        return self._channel("lower", [cur, [R[0], R[1], R[2] + 0.04], R], [self._yaw_r] * 3, [0.005, 0.005, 0.003], -1.0,
                             "lower the ball onto the ramp")

    def _up_lower(self, o):
        if o.finger > OPEN_MIN or o.finger < HOLD["ball"][0] * 0.5:
            return self._lost(o)
        if self._reached(o, tol=0.004):
            self._next()
            return ["at the release point"]

    def _release_stage(self, R, yaw):
        # the ball is let go from rest, as demonstrated: hold still over the release point, then the gripper term
        # opens; the arm waits until the fingers are clear before it retreats slowly
        st = self._hold_stage("release", R, gripper=-1.0, quat=_qmul(_yaw_quat(yaw - self.grasp["yaw"]), self.grasp["quat"]))
        self._release_open = 0
        self._release_wait = 0
        self._release_still = 0
        self._release_prev = None
        return st

    def _up_carry(self, o):
        if self.method == "scoop":
            if self._reached(o, tol=0.008):
                self._next()
            return None
        if o.p[2] > 0.12 and o.step % 3 == 0:          # ball in hand, measured from the front RGB-D
            m, W = masks(o.rgb, o.depth, o.extrinsic)
            b = ball_xyz(m, W, near=o.p, radius=0.06)
            if b is not None and b["n"] >= 20:
                self._ball_offs.append(np.asarray(b["xyz"]) - o.p)
        if self._reached(o, tol=0.006):
            self._next()
            return [f"over the release point ({len(self._ball_offs)} in-hand ball views)"]
        if o.finger > OPEN_MIN or o.finger < HOLD["ball"][0] * 0.5:
            return self._lost(o)

    def _up_release(self, o):
        self._q_now, self._yaw_now = o.q.copy(), float(o.rpy[2])
        if self._grip_override != 1.0:
            v = 0.0 if self._release_prev is None else float(np.linalg.norm(o.p - self._release_prev))
            self._release_prev = o.p.copy()
            self._release_still = self._release_still + 1 if v < 0.0005 else 0
            if self._release_still >= self.opts.get("release_dwell", 10):
                self._grip_override = 1.0              # gripper term opens with the arm at rest
                self._stage.gripper = 1.0
                return [f"arm at rest over the release point: gripper term opens"]
            return None
        if o.finger > OPEN_MIN:
            self._release_open += 1
        else:
            self._release_wait = getattr(self, "_release_wait", 0) + 1
            if self._release_wait % 15 == 0:          # fingers held by the slope: lift 3 mm and let them open
                p = o.p.copy()
                self._stage = self._hold_stage("release", p + [0, 0, 0.003], gripper=1.0, quat=self._stage.quat)
                self._changed = True
                return ["fingers not opening: lifted 3 mm"]
        if self._release_open >= 12:
            p = o.p.copy()
            rise = self.opts.get("ball_retreat_rise", 0.19)
            self._chain = [self._channel("retreat", [p, p + [0, 0, 0.01], p + [0, 0, rise]], [self._yaw_now] * 3,
                                         [0.0015, 0.006, 0.006], 1.0, "retreat well clear upward, then rest")]
            self._next()
            return ["released"]

    def _up_retreat(self, o):
        if self.method in ("poke", "hook", "scoop"):
            self._track_cube(o, radius=0.15)
        if self._reached(o, tol=0.01):
            self._next()

    def _up_watch(self, o):
        c = self._track_cube(o, radius=0.4)
        if c is not None and o.step % 50 == 0:           # diagnostics: cube rest pose (top-face heights) and target
            m, W = masks(o.rgb, o.depth, o.extrinsic)
            P = W[m["cube"]]
            P = P[np.linalg.norm(P[:, :2] - c, axis=1) < 0.05]
            if len(P) > 8:
                zs = np.percentile(P[:, 2], [50, 90, 99])
                self.log(f"  step {o.step}: watch: cube {np.round(c, 4).tolist()} to target {np.linalg.norm(c - self.target):.4f} m, "
                         f"cube z p50/p90/p99 {np.round(zs, 4).tolist()} ({len(P)} px)")
        if c is None or self.method not in ("ball", "cue") or self.trial != 1:
            return None
        # a scene reset may leave the arm where it is: the cube back at its start after it had moved
        if np.linalg.norm(c - self.cube0) > 0.03:
            self._cube_far = c.copy()
        elif getattr(self, "_cube_far", None) is not None and np.linalg.norm(c - self.cube0) < 0.01:
            self.cube_seen = self._cube_far
            return self._new_trial(o)
        return None

    def _dropped(self, o):
        """The held object is gone: the fingers opened, or closed fully (nothing between them) for 3 steps."""
        self._shut = getattr(self, "_shut", 0) + 1 if o.finger < 0.6 * HOLD[self.method][0] else 0
        return o.finger > OPEN_MIN or self._shut >= 3

    def _lost(self, o):
        self._grip_override = 1.0
        self.log(f"  step {o.step}: object lost (finger {o.finger:.4f}); back to reach")
        self._chain = []
        self._refresh_scene(o)
        self._enter_reach("object lost: policy grasps again")
        return ["object lost"]

    def _refresh_scene(self, o):
        from plus_scene import read_scene
        try:
            sc = read_scene(o.rgb, o.depth, o.extrinsic)
        except Exception:
            return
        if self.method == "ball" and sc["ball"] is not None:
            self.sc["ball"] = sc["ball"]
        if self.method == "cue":
            # the pivot is fixed and the grip sits on the stick line behind it: read the stick line (tan pixels,
            # most of them on the tip side) and put the grip at its known radius behind the pivot
            pv, front = self._cue_geometry()
            m, W = masks(o.rgb, o.depth, o.extrinsic)
            ln = stick_line(m, W, pv, pv, radius=0.40)
            if ln is not None and np.linalg.norm(ln["point"] - pv) > 0.03:
                d_tip = -np.asarray(ln["dir"])                      # stick_line points from the pixels toward pv
                old = self.sc["cue"]
                r0 = float(np.linalg.norm(np.asarray(self.sc0["cue"]["grip_xy"]) - pv))
                keep = dict(old)
                keep["grip_xy"] = (pv - d_tip * r0).tolist()
                keep["dir"] = d_tip.tolist()
                keep["yaw_deg"] = math.degrees(ang(d_tip))
                keep["tip_xy"] = (pv + d_tip * front).tolist()
                if abs(wrap(math.radians(keep["yaw_deg"] - old["yaw_deg"]))) > math.radians(2):
                    self.log(f"  cue re-read from the stick line: stick at {keep['yaw_deg']:.0f} deg, grip {np.round(keep['grip_xy'], 3).tolist()}")
                self.sc["cue"] = keep
        if self.method in ("hook", "poke", "scoop") and sc["tools"]:
            t0 = np.asarray(self.tool["handle_xy"])
            best = min(sc["tools"], key=lambda t: np.linalg.norm(np.asarray(t["handle_xy"]) - t0))
            if np.linalg.norm(np.asarray(best["handle_xy"]) - t0) < 0.15:
                self.tool = best

    # -- cue -----------------------------------------------------------------------------------------------------
    def _cue_geometry(self):
        """Pivot (xy, on the stick line) and tip-to-pivot length, read once from the reset frame (the pivot is fixed)."""
        if getattr(self, "_cue_pf", None) is not None:
            return self._cue_pf
        cu = self.sc["cue"]
        d = np.asarray(cu["dir"])
        lat = np.array([-d[1], d[0]])
        g0 = np.asarray(cu["grip_xy"])
        if cu["pivot"] is not None:
            pv = np.asarray(cu["pivot"][:2])
            pv = g0 + d * float((pv - g0) @ d) + lat * cu["line_offset"]      # onto the stick line
        else:
            pv = g0 + d * 0.08 + lat * cu["line_offset"]
        front = float(np.linalg.norm(np.asarray(cu["tip_xy"]) - pv))
        self._cue_pf = (pv, front)
        return pv, front

    def _stick(self, o):
        """Measured stick line (point, direction toward the cube) from the current frame, or None."""
        m, W = masks(o.rgb, o.depth, o.extrinsic)
        pv, _ = self._cue_geometry()
        return stick_line(m, W, pv, self.cube0)

    def _aim_point(self, pv):
        """Point the stick line must pass: the cube centre, shifted across the line by the trial-2 aim shift."""
        C = self.cube0
        u = unit(C - pv)
        return C + np.array([-u[1], u[0]]) * self.calib.get("aim_shift", 0.0)

    def _cue_chain(self, o):
        """Aim (closed loop on the measured stick line), then one stroke along the stick."""
        self._aim_iter = 0
        self._lines = []
        ln = self._stick(o)
        if ln is not None:
            self._lines.append(ln)
            pv, front = self._cue_geometry()
            d = ln["dir"]
            pv = ln["point"] + d * float((pv - ln["point"]) @ d)          # the pivot lies on the stick line
            self._cue_pf = (pv, front)
        return [self._aim_stage(o)]

    def _aim_stage(self, o):
        pv, _ = self._cue_geometry()
        A = self._aim_point(pv)
        ln = self._lines[-1] if self._lines else None
        d_now = ln["dir"] if ln is not None else unit(pv - o.p[:2])
        dphi = wrap(ang(A - pv) - ang(d_now))
        g = o.p.copy()
        r = float(np.linalg.norm(g[:2] - pv))
        n = max(int(abs(math.degrees(dphi)) / 1.0), 1)
        phi0 = ang(g[:2] - pv)
        yaw_now = float(self._yaw_now)
        pts = [[pv[0] + r * math.cos(phi0 + dphi * k / n), pv[1] + r * math.sin(phi0 + dphi * k / n), g[2]] for k in range(n + 1)]
        yaws = [yaw_now + dphi * k / n for k in range(n + 1)]
        self._aim_end = (np.array(pts[-1]), yaws[-1])
        self.log(f"  cue aim {self._aim_iter}: pivot {np.round(pv, 3).tolist()}, grip radius {r:.3f}, stick "
                 f"{math.degrees(ang(d_now)):.1f} deg, wanted {math.degrees(ang(A - pv)):.1f} deg: turn {math.degrees(dphi):.1f} deg")
        speed = max(r, 0.03) * math.radians(self.opts["aim_deg_step"])
        st = self._channel("aim", pts, yaws, speed, -1.0, "turn the cue about its pivot until the stick line meets the cube")
        st.yaw0 = float(self.grasp["yaw"])
        return st

    def _aim_check(self, o):
        """After an aim: re-measure the stick line; turn again if it misses the cube, else stroke."""
        self._aim_iter += 1
        ln = self._stick(o)
        pv, front = self._cue_geometry()
        if ln is not None and self._lines:
            l0 = self._lines[-1]
            sin = float(np.cross(l0["dir"], ln["dir"]))
            if abs(sin) > math.sin(math.radians(3)):
                # two stick lines at different angles cross at the pivot
                A = np.array([l0["dir"], -ln["dir"]]).T
                t = np.linalg.solve(A, ln["point"] - l0["point"])
                X = l0["point"] + t[0] * l0["dir"]
                if np.linalg.norm(X - pv) < 0.05:
                    tip0 = pv + self._first_dir() * front
                    self.log(f"  cue pivot from two stick lines: {np.round(pv, 3).tolist()} -> {np.round(X, 3).tolist()}")
                    pv = X
                    front = float(np.linalg.norm(tip0 - pv))
                    self._cue_pf = (pv, front)
        if ln is not None:
            self._lines.append(ln)
            d = ln["dir"]
            A = self._aim_point(pv)
            miss = float(np.cross(d, A - ln["point"]))
            self.log(f"  cue aim check {self._aim_iter}: stick {math.degrees(ang(d)):.1f} deg, line misses the aim point by {miss:+.4f} m")
            if abs(miss) > 0.004 and self._aim_iter < 4:
                return self._aim_stage(o)
        else:
            self.log("  cue aim check: stick line not found; stroke along the planned direction")
        return self._stroke_stage(o)

    def _first_dir(self):
        return self._lines[0]["dir"] if self._lines else unit(np.asarray(self.sc["cue"]["dir"]))

    def _stroke_stage(self, o):
        pv, front = self._cue_geometry()
        C = self.cube0
        d = self._lines[-1]["dir"] if self._lines else unit(C - pv)
        gap = float((C - pv) @ d) - CUBE_HALF - front
        D = float(np.linalg.norm(self.target - C)) if self.target is not None else self.calib["D_e"]
        k = self.calib["k"]
        x = (-1 + math.sqrt(1 + 4 * k * D)) / (2 * k)
        S = float(np.clip(gap + x, 0.03, 0.16))
        self.calib["stroke"] = {"trial": self.trial, "length": round(S, 4), "gap": round(gap, 4), "overtravel": round(x, 4),
                                "front": round(front, 4), "pivot": np.round(pv, 4).tolist(), "aims": self._aim_iter,
                                "dir_deg": round(math.degrees(ang(d)), 2), "k": round(k, 1), "D": round(D, 4)}
        self.log(f"  cue stroke: gap {gap:.3f}, overtravel {x:.3f} (k {k:.0f}; {self.calib.get('source')}), stroke {S:.3f} "
                 f"along {math.degrees(ang(d)):.1f} deg")
        p0 = o.p.copy()
        yaw = float(self._yaw_now)
        st = self._channel("stroke", [p0, p0 + np.r_[d * S, 0.0]], [yaw, yaw], S, -1.0, "one fast stroke along the stick")
        return st

    def _settle_stage(self, p, yaw):
        st = self._hold_stage("settle", p, -1.0, _qmul(_yaw_quat(yaw - self.grasp["yaw"]), self.grasp["quat"]))
        self._settle_n = 0
        return st

    def _up_aim(self, o):
        if self._dropped(o):
            return self._lost(o)
        if self._reached(o, tol=0.004):
            p, yaw = self._aim_end
            self._chain = [self._settle_stage(p, yaw)]
            self._next()

    def _up_settle(self, o):
        self._settle_n += 1
        if self._settle_n >= 10:
            self._chain = [self._aim_check(o)]
            self._next()

    def _up_stroke(self, o):
        if self._reached(o, tol=0.012):
            self._stroke_hold = getattr(self, "_stroke_hold", 0) + 1
            if self._stroke_hold > 3:
                self._stroke_hold = 0
                self._next()

    # -- trials --------------------------------------------------------------------------------------------------
    def _new_trial(self, o):
        out = [f"scene reset: trial {self.trial + 1}"]
        end = self.cube_seen
        info = {"trial": self.trial, "cube_end": None if end is None else np.round(end, 4).tolist(), "step": o.step}
        if self.method in ("ball", "cue") and self.trial == 1 and self.cube0 is not None:
            u = unit(self.target - self.cube0)
            D = float(np.linalg.norm(self.target - self.cube0))
            if end is not None:
                mv = end - self.cube0
                d1 = float(mv @ u)
                side = float(mv @ np.array([-u[1], u[0]]))
                info.update(travel_along=round(d1, 4), lateral=round(side, 4), wanted=round(D, 4))
                if self.method == "ball" and d1 > 0.01:
                    old = self.calib["release"]["drop"]
                    self.calib["drop"] = float(old * np.clip((D / d1) ** (1 / BALL_EXP), 0.4, 2.5))
                    info["drop"] = [round(old, 4), round(self.calib["drop"], 4)]
                    if abs(side) > 0.01:
                        # the cube went left (side > 0) of its line: hit it further left (less cut), and vice versa
                        lat = np.asarray(self.sc0["ramp"]["lat"])
                        n = np.array([-u[1], u[0]])
                        eps = math.degrees(math.atan2(side, max(d1, 0.02)))
                        shift = CUT_M_PER_DEG * eps * float(np.sign(n @ lat) or 1.0)
                        self.calib["offset"] = float(np.clip(self.calib.get("offset", 0.0) + shift, -0.02, 0.02))
                    info["release_offset"] = round(self.calib.get("offset", 0.0), 4)
                if self.method == "cue" and d1 > 0.005:
                    st = self.calib["stroke"]
                    x1 = st["overtravel"]
                    if d1 > x1 + 0.005:
                        self.calib["k"] = float(np.clip((d1 - x1) / x1 ** 2, 1.0, 2000))
                    else:
                        self.calib["k"] = self.calib["k"] * 3
                    if abs(side) > 0.01 and d1 > 0.03:
                        # cut: the cube went left (side > 0): hit it further left (aim point shifted left), and vice versa
                        eps = math.degrees(math.atan2(side, d1))
                        self.calib["aim_shift"] = float(np.clip(self.calib.get("aim_shift", 0.0) + CUT_M_PER_DEG * eps, -0.008, 0.008))
                    info["k"] = round(self.calib["k"], 1)
                    info["aim_shift"] = round(self.calib.get("aim_shift", 0.0), 4)
        self.trial_log.append(info)
        self.log(f"  step {o.step}: {out[0]}; trial-1 result {info}")
        self.trial += 1
        self.cube_seen = None
        self._cube_far = None
        self.sc = copy.deepcopy(self.sc0)
        self.tool = copy.deepcopy(self.tool0)
        self._grip_override = None
        self._chain = []
        self.prev_p = o.p.copy()
        self.policy_reset_request = True          # runtime resets the policy's episode memory
        self._enter_reach("trial 2: policy grasps again")
        return out

    # -- poke ------------------------------------------------------------------------------------------------------
    def _tool_offsets(self):
        """Tool points at the grasp, relative to the TCP in the gripper's yaw frame."""
        t, g = self.tool, self.grasp
        d = np.asarray(t["dir"])
        lat = np.array([-d[1], d[0]])
        h = np.asarray(t["handle_xy"])
        head = t.get("head") or {"along": [t.get("shaft_len", 0.3), t.get("shaft_len", 0.3) + 0.02], "across": [-0.01, 0.01]}
        pts = {"tip": h + d * (head["along"][1] - 0.013),                 # poke: the ball-tip centre
               "bar": h + d * head["along"][0] + lat * self._bar_lateral(head),   # hook: bar inner face, cube inside the L
               "pan": h + d * (0.5 * (head["along"][0] + head["along"][1])), "pan_lip": h + d * head["along"][1],
               "dir": h + d, "rear": h - d * 0.035, "end": h + d * head["along"][1],
               "head_a": h + d * head["along"][0] + lat * head["across"][0],
               "head_b": h + d * head["along"][0] + lat * head["across"][1],
               "head_c": h + d * head["along"][1] + lat * head["across"][0],
               "head_d": h + d * head["along"][1] + lat * head["across"][1]}
        out = {}
        for k, X in pts.items():
            out[k] = rot(X - g["p"][:2], -g["yaw"])
        out["dir"] = unit(out["dir"] - rot(h - g["p"][:2], -g["yaw"]))
        return out

    @staticmethod
    def _bar_lateral(head):
        """Lateral place of the cube centre along the hook bar: inside the L, clear of the shaft."""
        a0, a1 = head["across"]
        far = a1 if abs(a1) >= abs(a0) else a0
        mag = min(max(0.032, abs(far) - 0.026), max(abs(far) - 0.01, 0.0))
        return math.copysign(mag, far)

    def _transit_z(self):
        """TCP height for carrying a hand tool across the table: clear of the ramp top and other objects (the
        demonstrations carry tools at 0.21-0.25 m)."""
        top = self.sc["ramp"]["top_z"] if self.sc.get("ramp") else 0.0
        return float(max(0.21, top + 0.12))

    def _tcp_for(self, point_key, point_xy, yaw):
        """TCP xy that puts the tool point `point_key` at `point_xy` when the gripper yaw is `yaw`."""
        return np.asarray(point_xy) - rot(self._offs[point_key], yaw)

    def _poke_chain(self, o):
        self._offs = self._tool_offsets()
        g = self.grasp["p"].copy()
        return [self._channel("lift", [g, g + [0, 0, self._transit_z() - g[2]]], None, 0.006, -1.0, "lift the tool"),
                lambda: self._poke_align(self.cube0)]

    def _obstacles(self):
        """Table-level footprints of everything but the cube and the held tool: ramp quad, ball, other tools, cue."""
        sc, out = self.sc, []
        rp = sc.get("ramp")
        if rp:
            dn, lt = np.asarray(rp["down"]), np.asarray(rp["lat"])
            toe, top, w = np.asarray(rp["toe_xy"]), np.asarray(rp["top_xy"]), rp["width"] / 2
            # a tool held 1-2 cm above the table rides over the lowest ~2 cm of the slope at the toe (as the expert's does)
            toe = toe - dn * min(0.022 / max(math.tan(math.radians(rp["grade_deg"])), 0.2), 0.04)
            out.append(("ramp", "poly", [toe + lt * w, toe - lt * w, top - lt * w, top + lt * w], 0.0))
        if sc.get("ball") and self.method != "ball":
            out.append(("ball", "seg", [np.asarray(sc["ball"]["xyz"][:2])] * 2, sc["ball"]["radius"] + 0.005))
        for k, t in enumerate(sc["tools"]):
            if self.tool is not None and np.linalg.norm(np.asarray(t["handle_xy"]) - np.asarray(self.tool["handle_xy"])) < 0.03:
                continue
            out.append((f"T{k}", "seg", [np.asarray(t["handle_xy"]), np.asarray(t["tip_xy"])], 0.025))
        if sc.get("cue") and self.method != "cue":
            cu = sc["cue"]
            out.append(("cue", "seg", [np.asarray(cu["grip_xy"]), np.asarray(cu["tip_xy"])], 0.025))
        return out

    @staticmethod
    def _dist_seg(p, a, b):
        ab = b - a
        t = 0.0 if ab @ ab < 1e-12 else float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
        return float(np.linalg.norm(p - (a + t * ab)))

    def _clearance(self, tcp_xy, yaw):
        """Smallest distance between the held tool's footprint (and the hand) and any obstacle; < 0 means overlap."""
        pts = []
        R = lambda k: np.asarray(tcp_xy) + rot(self._offs[k], yaw)
        outline = [("rear", "end"), ("head_a", "head_b"), ("head_c", "head_d"), ("head_a", "head_c"), ("head_b", "head_d")]
        for a, b in outline:
            A, B = R(a), R(b)
            n = max(int(np.linalg.norm(B - A) / 0.01), 1)
            pts += [A + (B - A) * i / n for i in range(n + 1)]
        hand = [np.asarray(tcp_xy)]
        best = np.inf
        for name, kind, geo, r in getattr(self, "_obs", []):
            for P, extra in [(q, 0.008) for q in pts] + [(q, 0.05) for q in hand]:
                if kind == "poly":
                    inside = all(np.cross(geo[(i + 1) % 4] - geo[i], P - geo[i]) * np.cross(geo[(i + 1) % 4] - geo[i], geo[(i + 2) % 4] - geo[i]) >= 0
                                 for i in range(4))
                    d = -0.01 if inside else min(self._dist_seg(P, geo[i], geo[(i + 1) % 4]) for i in range(4))
                else:
                    d = self._dist_seg(P, geo[0], geo[1]) - r
                best = min(best, d - extra)
        return best

    def _choose_yaw(self, point_key, place_xy, u, z, alphas, seed_q, travel=0.0):
        """Gripper yaw for a tool point placed at place_xy with the tool axis within alphas of direction u.

        Candidates must be reachable (IK at the start and the end of the travel along u) and keep the tool's
        footprint clear of the ramp and the other objects at the start, middle and end of the travel; the cost
        prefers the straight axis and small turns of the wrist. Returns (cost, yaw, tcp, alpha) or None.
        """
        self._obs = self._obstacles()
        best, fallback = None, None
        table = []
        for a in alphas:
            want = ang(u) + math.radians(a)                       # tool axis direction in the world
            yaw = self.grasp["yaw"] + wrap(want - ang(self._offs["dir"]) - self.grasp["yaw"])
            for y in (yaw, yaw - 2 * np.pi, yaw + 2 * np.pi):
                tcp = self._tcp_for(point_key, place_xy, y)
                end = tcp + np.asarray(u) * travel
                dist = float(np.linalg.norm(tcp - BASE_XY))
                dist_e = float(np.linalg.norm(end - BASE_XY))
                if abs(y) > math.radians(200):
                    continue
                if not (REACH_R[0] < dist < REACH_R[1] and REACH_R[0] < dist_e < REACH_R[1]):
                    table.append(f"{a:+d}:reach")
                    continue
                # the whole planned motion, sampled every 8 mm with the wrist turn spread over the transit as the
                # channel does: up, across at the transit height, down, then the contact travel
                z_up = self._transit_z()
                cur = np.asarray(self.prev_p, dtype=float)
                verts = [cur, np.array([cur[0], cur[1], max(cur[2], z_up)]), np.array([tcp[0], tcp[1], z_up]),
                         np.array([tcp[0], tcp[1], z]), np.array([end[0], end[1], z])]
                vyaw = [self._yaw_now, self._yaw_now, y, y, y]
                samples = []
                for i in range(len(verts) - 1):
                    n = max(int(np.linalg.norm(verts[i + 1] - verts[i]) / 0.008), 1)
                    for j in range(1, n + 1):
                        f = j / n
                        samples.append((verts[i] + f * (verts[i + 1] - verts[i]), vyaw[i] + f * (vyaw[i + 1] - vyaw[i])))
                if not self._ik_chain_ok([q for q, _ in samples], [w for _, w in samples], seed_q):
                    table.append(f"{a:+d}:ik({self._ik_why})")
                    continue
                clr = min(self._clearance(tcp + np.asarray(u) * travel * f, y) for f in (0.0, 0.5, 1.0))
                table.append(f"{a:+d}:{clr:+.3f}" + ("(IK branch change high up)" if self._ik_soft else ""))
                cost = abs(a) / 30 + abs(y - self.grasp["yaw"]) / math.pi + (2.0 if self._ik_soft else 0.0)
                if clr < 0.0:
                    if fallback is None or clr > fallback[0]:
                        fallback = (clr, (cost + 10, y, tcp, a))
                    continue
                if best is None or cost < best[0]:
                    best = (cost, y, tcp, a)
        self.log(f"  tool pose candidates (alpha: clearance): {' '.join(table)}")
        if best is None and fallback is not None:
            self.log(f"  no candidate keeps the tool clear of the other objects; the clearest has {fallback[0]:+.3f} m")
            best = fallback[1]
        return best

    def _poke_align(self, C, back=0.035):
        g = self.grasp
        u = unit(self.target - C)
        r_tip = 0.013
        tip_pre = C - u * (CUBE_HALF + r_tip + back)
        zp = g["p"][2] + 0.010
        L = float(np.linalg.norm(self.target - C)) + back
        best = self._choose_yaw("tip", tip_pre, u, zp, [0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60], self._seed_q, travel=L)
        if best is None:
            self.log("  poke: no reachable push pose; trying the straight one anyway")
            y = g["yaw"] + wrap(ang(u) - ang(self._offs["dir"]) - g["yaw"])
            best = (0, y, self._tcp_for("tip", tip_pre, y), 0)
        _, y, tcp, a = best
        L = float(np.linalg.norm(self.target - C)) + back
        z_up = self._transit_z()
        cur = self.prev_p.copy()
        pts = [cur, [cur[0], cur[1], max(cur[2], z_up)], [tcp[0], tcp[1], z_up], [tcp[0], tcp[1], zp]]
        yaw_now = self._yaw_now
        yaws = [yaw_now, yaw_now, y, y]
        self._push = {"u": u, "yaw": y, "tcp0": np.array([tcp[0], tcp[1], zp]), "L": L, "alpha": a, "C": np.asarray(C, float).copy()}
        self.log(f"  {self.method}: push direction {math.degrees(ang(u)):.0f} deg, tool axis off by {a} deg, gripper yaw "
                 f"{math.degrees(y):.0f}, TCP start {np.round(tcp, 3).tolist()}, push {L:.3f} m")
        return self._channel("align", pts, yaws, [0.006, 0.006, 0.006, 0.003], -1.0,
                             "tool tip behind the cube on the cube-target line")

    @property
    def _seed_q(self):
        return self._q_now

    def _up_lift(self, o):
        self._q_now, self._yaw_now = o.q.copy(), float(o.rpy[2])
        if self._dropped(o):
            return self._lost(o)
        if self._reached(o, tol=0.01):
            self._next()

    def _up_align(self, o):
        self._q_now, self._yaw_now = o.q.copy(), float(o.rpy[2])
        if self._dropped(o):
            return self._lost(o)
        if self._reached(o, tol=0.006) and self.method == "scoop":
            self._next()
        elif self._reached(o, tol=0.006):
            P = self._push
            c = self._track_cube(o, radius=0.15)
            if c is not None and np.linalg.norm(c - P["C"]) > 0.015 and self.n_replans < self.opts["max_replans"]:
                self.n_replans += 1
                cur = o.p.copy()
                self._line0 = c.copy()
                self._chain = [self._channel("backoff", [cur, cur + [0, 0, 0.04]], [self._yaw_now] * 2, 0.004, -1.0,
                                             "lift off: the cube is not where the tool was placed"),
                               lambda: self._poke_align(c) if self.method == "poke" else self._hook_align(c)]
                self._next()
                return [f"cube moved {np.linalg.norm(c - P['C']):.3f} m before contact: re-align ({self.n_replans})"]
            end = P["tcp0"] + np.r_[P["u"] * P["L"], 0.0]
            name = "push" if self.method == "poke" else "drag"
            sp = self.opts["push_speed"] if self.method == "poke" else self.opts["drag_speed"]
            if hasattr(self, "_c_contact"):
                del self._c_contact
            self._chain = [self._channel(name, [P["tcp0"], end], [P["yaw"], P["yaw"]], sp, -1.0,
                                         "push the cube along the line" if name == "push" else "drag the cube to the target")]
            self._next()

    def _up_push(self, o):
        return self._up_contact(o)

    def _up_drag(self, o):
        return self._up_contact(o)

    def _up_contact(self, o):
        self._q_now, self._yaw_now = o.q.copy(), float(o.rpy[2])
        if self._dropped(o):
            return self._lost(o)
        c = self._track_cube(o, radius=0.08)
        P = self._push
        if c is not None:
            if np.linalg.norm(c - self.target) < 0.006:
                return self._finish_contact(o, "cube on the target")
            rel = c - (self.cube0 if not hasattr(self, "_line0") else self._line0)
            side = abs(float(rel @ np.array([-P["u"][1], P["u"][0]])))
            along_t = float((self.target - c) @ P["u"])
            if along_t < -0.004:
                return self._finish_contact(o, "cube past the target centre")
            rem = float(np.linalg.norm(self.target - c))
            if side > 0.03 and self.n_replans < self.opts["max_replans"] and rem > 0.04:
                self.n_replans += 1
                self._line0 = c.copy()
                cur = o.p.copy()
                back = cur - np.r_[P["u"] * 0.03, -0.02]
                self._chain = [self._channel("backoff", [cur, back], [self._yaw_now] * 2, 0.004, -1.0, "back off to re-align"),
                               lambda: self._poke_align(c) if self.method == "poke" else self._hook_align(c)]
                self._next()
                return [f"cube {side:.3f} m off the line: re-align ({self.n_replans})"]
            if rem > 0.012 and o.step - getattr(self, "_steer_step", -99) >= 16:
                ev = self._steer(o, c)
                if ev:
                    return ev
        prog = self._stage.project(o.p)[0]
        if prog > getattr(self, "_stall_best", -1.0) + 0.005 or getattr(self, "_stall_stage", None) is not self._stage:
            self._stall_best, self._stall_step, self._stall_stage = prog, o.step, self._stage
        elif o.step - self._stall_step > 64:
            self._stall_stage = None
            c = self.cube_seen
            if c is not None and np.linalg.norm(c - self.target) > 0.02 and self.n_replans < self.opts["max_replans"]:
                self.n_replans += 1
                self._line0 = c.copy()
                cur = o.p.copy()
                self._chain = [self._channel("backoff", [cur, cur + [0, 0, 0.04]], [self._yaw_now] * 2, 0.004, -1.0,
                                             "lift off: no progress along the contact path"),
                               lambda: self._poke_align(c) if self.method == "poke" else self._hook_align(c)]
                self._next()
                return [f"no progress along the contact path for 64 steps: re-align ({self.n_replans})"]
            return self._finish_contact(o, "no progress along the contact path for 64 steps")
        if self._reached(o, tol=0.004):
            return self._finish_contact(o, "end of the path")

    def _steer(self, o, c):
        """Closed-loop push / drag: once the cube moves with the tool, the contact channel is rebuilt from the current
        pose as a straight channel that translates the tool by the cube's remaining displacement to the target
        (the observed tool-cube contact is kept; the gripper yaw is kept). Rebuilt when the cube's bearing to the
        target has turned by more than 3 degrees or the channel's end is more than 8 mm off."""
        P = self._push
        if not hasattr(self, "_c_contact"):
            self._c_contact = np.asarray(c, dtype=float).copy()
        if float((c - self._c_contact) @ P["u"]) < 0.01:         # the cube has not yet moved with the tool
            return None
        u1 = unit(self.target - c)
        end = o.p[:2] + (self.target - c) + u1 * 0.003
        if abs(wrap(ang(u1) - ang(P["u"]))) < math.radians(3) and np.linalg.norm(end - self._stage.pts[-1][:2]) < 0.008:
            return None
        self._steer_step = o.step
        z = o.p[2]
        pts = [o.p.copy(), np.array([end[0], end[1], z])]
        name = self._stage.name
        sp = self.opts["push_speed"] if name == "push" else self.opts["drag_speed"]
        st = self._channel(name, pts, [P["yaw"]] * 2, sp, -1.0, "steer: tool moved by the cube's remaining displacement")
        P["u"] = u1
        self._line0 = np.asarray(c, dtype=float).copy()       # off-line drift is measured from the new line
        self._stage = st
        self._changed = True
        self.hist[-1].setdefault("steers", 0)
        self.hist[-1]["steers"] += 1
        return [f"steer: cube-target bearing now {math.degrees(ang(u1)):.0f} deg (cube seen {np.round(c, 3).tolist()}, "
                f"TCP {np.round(o.p[:2], 3).tolist()})"]

    def _up_backoff(self, o):
        self._q_now, self._yaw_now = o.q.copy(), float(o.rpy[2])
        if self._reached(o, tol=0.008):
            self._next()

    def _finish_contact(self, o, why):
        cur = o.p.copy()
        u = self._push["u"]
        if self.method == "poke":
            pts = [cur, cur - np.r_[u * 0.04, 0.0], cur - np.r_[u * 0.04, -0.04]]
        else:                                        # hook: bar back off the cube's far face before it rises
            pts = [cur, cur - np.r_[u * 0.02, 0.0], cur - np.r_[u * 0.02, -0.05]]
        self._chain = [self._channel("retreat", pts, [self._yaw_now] * len(pts), 0.003, -1.0, "tool away from the cube (wrist kept)")]
        self._next(why)
        return [why]

    # -- hook ------------------------------------------------------------------------------------------------------
    def _hook_chain(self, o):
        self._offs = self._tool_offsets()
        g = self.grasp["p"].copy()
        return [self._channel("lift", [g, g + [0, 0, self._transit_z() - g[2]]], None, 0.006, -1.0, "lift the hook"),
                lambda: self._hook_align(self.cube0)]

    def _hook_align(self, C):
        g = self.grasp
        u = unit(self.target - C)
        gap = 0.012
        bar_pre = C - u * (CUBE_HALF + 0.006 + gap + 0.02)      # bar lowered 2 cm beyond its contact place
        zp = g["p"][2] + 0.010
        Lh = float(np.linalg.norm(self.target - C)) + 0.032
        best = self._choose_yaw("bar", bar_pre, -u, zp, [0, 10, -10, 20, -20, 30, -30], self._seed_q, travel=-Lh)
        if best is None:
            y = g["yaw"] + wrap(ang(-u) - ang(self._offs["dir"]) - g["yaw"])
            best = (0, y, self._tcp_for("bar", bar_pre, y), 0)
            self.log("  hook: no reachable drag pose found by IK; using the straight one")
        _, y, tcp, a = best
        L = float(np.linalg.norm(self.target - C)) + gap + 0.02
        z_up = self._transit_z()
        cur = self.prev_p.copy()
        pts = [cur, [cur[0], cur[1], max(cur[2], z_up)], [tcp[0], tcp[1], z_up], [tcp[0], tcp[1], zp]]
        yaws = [self._yaw_now, self._yaw_now, y, y]
        self._push = {"u": u, "yaw": y, "tcp0": np.array([tcp[0], tcp[1], zp]), "L": L, "alpha": a, "C": np.asarray(C, float).copy()}
        self.log(f"  hook: drag direction {math.degrees(ang(u)):.0f} deg, gripper yaw {math.degrees(y):.0f}, TCP start "
                 f"{np.round(tcp, 3).tolist()}, drag {L:.3f} m")
        return self._channel("align", pts, yaws, [0.006, 0.006, 0.006, 0.003], -1.0, "hook bar beyond the cube")

    # -- scoop -----------------------------------------------------------------------------------------------------
    def _scoop_chain(self, o):
        """Pan flat on the table in front of the cube, pushed under it, lifted, carried over the target, tilted."""
        self._offs = self._tool_offsets()
        g = self.grasp["p"].copy()
        return [self._channel("lift", [g, g + [0, 0, self._transit_z() - g[2]]], None, 0.006, -1.0, "lift the scoop"),
                lambda: self._scoop_align(self.cube0)]

    def _scoop_align(self, C):
        g = self.grasp
        # approach direction: from the side opposite the target, pan lip leading toward the cube
        u = unit(C - self.target)
        lip_pre = C - u * (CUBE_HALF + 0.03)
        zp = g["p"][2] + 0.008
        best = self._choose_yaw("pan_lip", lip_pre, u, zp, [0, 15, -15, 30, -30], self._seed_q)
        if best is None:
            y = g["yaw"] + wrap(ang(u) - ang(self._offs["dir"]) - g["yaw"])
            best = (0, y, self._tcp_for("pan_lip", lip_pre, y), 0)
        _, y, tcp, a = best
        z_up = self._transit_z()
        cur = self.prev_p.copy()
        pts = [cur, [cur[0], cur[1], max(cur[2], z_up)], [tcp[0], tcp[1], z_up], [tcp[0], tcp[1], zp]]
        yaws = [self._yaw_now, self._yaw_now, y, y]
        pan_c = self._tcp_for("pan", C, y)          # TCP that puts the pan centre under the cube
        under = np.array([pan_c[0], pan_c[1], zp])
        over_t = self._tcp_for("pan", self.target, y)
        self._push = {"u": u, "yaw": y, "tcp0": np.array([tcp[0], tcp[1], zp]), "L": 0.0, "alpha": a}
        self.log(f"  scoop: approach {math.degrees(ang(u)):.0f} deg, yaw {math.degrees(y):.0f}")
        return [self._channel("align", pts, yaws, [0.006, 0.006, 0.006, 0.003], -1.0, "pan lip at the cube"),
                ][0] if False else self._scoop_rest(pts, yaws, under, over_t, y)

    def _scoop_rest(self, pts, yaws, under, over_t, y):
        z_c = 0.12
        self._chain = [self._channel("scoop", [np.asarray(pts[-1]), under], [y, y], 0.0015, -1.0, "pan under the cube"),
                       self._channel("carry", [under, under + [0, 0, z_c - under[2]], [over_t[0], over_t[1], z_c],
                                               [over_t[0], over_t[1], 0.06]], [y] * 4, 0.003, -1.0, "carry over the target")]
        return self._channel("align", pts, yaws, [0.006, 0.006, 0.006, 0.003], -1.0, "pan lip at the cube")

    def _up_scoop(self, o):
        if self._reached(o, tol=0.005):
            self._next()
