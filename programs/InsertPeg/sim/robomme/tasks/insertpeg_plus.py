"""Task field for RoboMME-Plus InsertPeg: grasp the demonstrated end of the demonstrated peg and insert the other end
into the box from the demonstrated side, through a tight hole whose position is measured at run time.

Plus patterns (3 released demos, work/ana/):
  - 4-5 two-coloured pegs (10 cm, ~2 cm square section) around one box (10 x 8 cm top, 8 cm tall), hole along the
    box's long axis, 20.4-23.1 mm wide (original 34 mm);
  - the conditioning video grasps one end of one peg (fingers close at TCP z ~0.010-0.012 m), lifts it to ~0.24 m,
    turns it in place, carries it to ~0.20 m out from the box centre at ~0.17 m, descends to hole height ~0.15 m
    out, then slides it in along the hole axis (2-3 mm/step to the entrance, ~0.4-1 mm/step inside);
  - the execution starts from the video's first layout (pegs and box unchanged), but the HOLE is not where the video
    inserted: its height and lateral position inside the box change. The video gives which peg, which end and which
    side; the hole is measured from the wrist camera (depth: the gap in the box's entrance face) at the look pose;
  - the held peg can sit a few degrees off the hand axis (demos: +3.3, -3.0, -0.2 deg); the expert aligned the peg,
    not the hand, with the hole axis.

Stages of the field state z = (stage, ledger):
  pick     policy (original task wording): grasp the video's grasp point. Hand-over 5 cm above it, workspace a
           3 cm cylinder; bumps on the other end of that peg, on the other pegs (depth) and the box; gripper term: a
           closure far from the grasp point along the peg (toward the other end) or across it is kept open.
           Recovery ladder: re-handoff at the grasp pose with the video's grasp yaw, then (adaptive W_k) the field
           closes the gripper. Transition: fingers holding for 5 steps after a low closure.
  lift     field (channel stage, empty workspace): raise the held peg to CARRY_Z; measure the peg in the hand.
  carry    field: turn the hand in place so that the insert end will point into the box along the hole axis (the
           expert turned in place), carry to the look pose on the demonstrated side (LOOK_OUT out, LOOK_Z high).
  look     field: hold still; the hole from the entrance-face gap in the wrist depth (median of consistent views;
           fallbacks: interior points, the video's insertion line, the box centre).
  descend  field: above the standoff, down to hole height at the standoff (peg tip STANDOFF_GAP from the face),
           align (integral term on the measured TCP error).
  insert   field stroke along the hole axis (empty W_k, the degenerate case: the field pushes the aligned peg), fast
           to the face, slow inside, until the episode ends or the TCP is END_OUT from the box centre. A jam (no
           progress) backs off to the standoff and retries with a small offset while the step budget allows.
           opts insert_by="policy": the policy pushes inside a narrow corridor workspace on the axis instead.
  hold     field: keep the peg at the final depth (a little deeper after a while).
Premises checked every step without model calls: the peg held (fingers closed on nothing -> pick again at the drop
point, re-localised by depth), progress of every stroke, the remaining step budget.
"""
from __future__ import annotations

import traceback

import numpy as np

from field import Bump, Stage, Workspace, correction_path

APPROACH = 0.05           # hand-over height above the grasp point
R_PICK = 0.03             # pick workspace radius
HOLD = (0.002, 0.034)     # finger opening while a peg is held
LOST_MAX = 0.0015         # finger opening below this: closed on nothing
CLOSE_Z = 0.05            # a grasp closes below this TCP height
ALONG_OK = (-0.022, 0.016)  # allowed closure along the peg from the video's grasp point (toward the insert end +)
ACROSS_OK = 0.012         # allowed closure across the peg
CARRY_Z = 0.22            # carry height (expert lift 0.237)
LOOK_Z = 0.17             # look pose height (expert 0.165-0.175)
LOOK_OUT = 0.20           # look pose distance from the box centre along the axis (expert 0.20-0.21)
STANDOFF_GAP = 0.02       # peg tip distance from the box face at the standoff
TIP = 0.075               # TCP to insert tip along the peg for a grasp at the grasp end's centre (10 cm peg)
END_OUT = 0.075           # push until the TCP is this far out from the box centre (insert end ~2.5 cm from it;
                          #   expert final 0.087-0.097)
END_DEEPER = 0.06         # after holding at END_OUT without the episode ending
MOVE_STEP = 0.012         # m per action of field carries
PUSH_FAST = 0.003         # m per action to the face
PUSH_SLOW = 0.001         # m per action inside the hole (expert 0.4-1 mm)
LEAD_MAX = 0.003          # commanded position at most this far ahead of the measured TCP along the axis
ALIGN_TOL = 0.0008        # m, TCP alignment tolerance at the standoff
ALIGN_STEPS = 24          # alignment steps after arriving at the standoff
JAM_STEPS, JAM_PROGRESS = 6, 0.0005
RETRY_MIN_STEPS = 90      # a retry from the standoff needs this many steps left
SEARCH_MIN_STEPS = 25     # a search try needs this many steps left
BACKOFF = 0.004           # back-off along the line before the next search offset
ACROSS_BIAS = 0.00084     # hole across correction (m, box frame): the face gap reads ~0.5-1 mm short (fake Plus geometry
                          #   5 layouts: -0.49..-0.95 mm; Plus demos: the expert's final TCP 0.2-1.8 mm further)
Z_BIAS = -0.0006          # hole height correction (m): both face edges read ~0.6 mm high (fake Plus geometry, 40
                          #   views: top +0.1..+2.2 mm, bottom 0.0..+0.95 mm)
BAD_HOLD = 0.013          # finger opening above this while holding: the peg is gripped on its diagonal (rolled)
HOLE_W = (0.017, 0.038)   # plausible measured hole widths (m; Plus 20.4-23.1 mm, original 34 mm)
LOOK_VIEWS, LOOK_MAX = 5, 16
Q7_LIMIT = 2.80           # wrist joint range used for the turn direction (Panda limit 2.8973)
DZ_RANGE = (-0.008, 0.025)  # TCP minus the held peg's centre (m): Plus hard start s1 grasped the peg's top 6 mm
                            # (TCP 14.8 mm above the peg centre; the old +-8 mm clip put the tip 8 mm low)
HIGH_GRASP = 0.006       # a closure with the TCP this far above the peg's centre height is kept open
HIGH_STEPS = 4           # (pool, original RoboMME: grasps > 16 mm high succeeded 13/16, others 84/84; Plus s1/s2-hard
                         # grasped 14 mm high and jammed at the face); after this many such steps the field re-hands over
SLIDE_PRESS = 0.0012     # slide search: goal this far past the face contact (m)
SLIDE_PITCH = 0.0003     # spiral pitch (m); the tip must overlap the opening within the hole clearance
SLIDE_DS = 0.00025       # spiral arc per action (m)
SLIDE_R = 0.002          # spiral radius limit (m): ~170 actions
SLIDE_ENTER = 0.0015     # progress past the face contact that counts as entered (m)
BAD_GRASPS_MAX = 3       # releases of a peg gripped on its diagonal; from the BAD_GRASPS_FIELD-th the field closes
BAD_GRASPS_FIELD = 2
KC_AGREE_MAX, KC_AGREE = 16.0, 4.0   # deg: beyond KC_MAX the yaw needs the other camera within KC_AGREE
KC_MAX = 8.0             # deg: a larger in-hand yaw fit is rejected (fake check: true in-hand yaw up to 6.2 deg)
TURN_PER_PLAN = 8.0       # deg of orientation target advance per plan (runtime turns at most 2 deg per action)
OFFSETS = [(0.0, 0.0), (0.001, 0.0), (-0.001, 0.0), (0.0, 0.001), (0.0, -0.001), (0.002, 0.0), (-0.002, 0.0),
           (0.0, 0.002), (0.0, -0.002)]   # retry offsets (across, z) in metres
_q = 0.00035
SEARCH = [(0.0, 0.0, 0.0)]
for _k in (1, 2, 3, 4):           # z first (the top edge of the face is the noisiest reading), then across, then both;
    SEARCH += [(0.0, _k * _q, 0.0), (0.0, -_k * _q, 0.0), (_k * _q, 0.0, 0.0), (-_k * _q, 0.0, 0.0)]
    if _k <= 2:                   # the in-hand yaw is measured to ~1 deg; a 0.4 mm clearance over the entry length
        SEARCH += [(0.0, 0.0, 0.5 * _k), (0.0, 0.0, -0.5 * _k)]    # tolerates ~0.5 deg: yaw offsets come early
        SEARCH += [(_k * _q, _k * _q, 0.0), (-_k * _q, -_k * _q, 0.0), (_k * _q, -_k * _q, 0.0), (-_k * _q, _k * _q, 0.0)]
SEARCH += [(0.0, 5 * _q, 0.0), (0.0, -5 * _q, 0.0), (0.0, 6 * _q, 0.0),
           (0.0, -6 * _q, 0.0)]       # local search on jams: (across m, z m, yaw deg)
ORIG_PROMPT = ("watch the video carefully, then grasp the same end of the same peg you've picked before and insert it "
               "into the same side of the box")   # the original RoboMME InsertPeg instruction (the policy's training wording)


def quat_yaw(yaw_deg):
    """Top-down gripper orientation (w, x, y, z) with the hand x axis at `yaw_deg`: qz(yaw) * q(rpy -180, 0, 0)
    = (0, cos(yaw/2), sin(yaw/2), 0) (a half turn about the horizontal axis at yaw/2)."""
    t = np.radians(yaw_deg) / 2
    return np.array([0.0, np.cos(t), np.sin(t), 0.0])


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class InsertPegPlusField:
    """Task field of RoboMME-Plus InsertPeg (see the module docstring).

    Args:
        ev: Video evidence (tools/insertpeg/plus_ip_video.analyse): grasp, side, e_ins, line.
        box: Box top face (tools/insertpeg/plus_hole.box_top) or None.
        pegs: Lying pegs at reset (plus_hole.pegs) for the bumps.
        instruction: The task instruction (logged; the policy gets `prompt`).
        home: TCP at the start of control.
        step_limit: Control step limit of the episode.
        log, trace: Callables for the run log and the premise trace.
        insert_by: "field" (stroke, empty W_k) or "policy" (corridor workspace).
        peg_top: Peg top height at reset (m) = the peg's section.
    """

    def __init__(self, ev, box, pegs, instruction, home, step_limit=None, log=None, trace=None, insert_by="field",
                 peg_top=0.0205, prompt=ORIG_PROMPT, look_z=LOOK_Z, look_out=LOOK_OUT, carry_z=CARRY_Z,
                 end_out=END_OUT, standoff_gap=STANDOFF_GAP, push_slow=PUSH_SLOW, z_bias=Z_BIAS, across_bias=ACROSS_BIAS,
                 look_turn=True, slide_search=True):
        self.ev, self.box, self.instruction, self.prompt = ev, box, instruction, prompt
        self.log = log or (lambda m: None)
        self.trace = trace or (lambda d: None)
        self.step_limit = int(step_limit or 800)
        self.insert_by = insert_by
        self.look_z, self.look_out, self.carry_z, self.end_out = look_z, look_out, carry_z, end_out
        self.standoff_gap, self.push_slow = standoff_gap, push_slow
        self.z_bias, self.across_bias = z_bias, across_bias
        g = ev["grasp"]
        self.G = np.array(g["p"], dtype=float)
        self.G[2] = float(np.clip(self.G[2], 0.006, 0.02))
        self.yaw_e = float(g["yaw"])
        e = ev.get("e_ins") or [np.cos(np.radians(self.yaw_e)), np.sin(np.radians(self.yaw_e))]
        self.e_ins = np.asarray(e, float)[:2]
        self.e_ins = self.e_ins / (np.linalg.norm(self.e_ins) + 1e-9)
        self.n_ins = np.array([-self.e_ins[1], self.e_ins[0]])
        self.side = ev.get("side")
        self.peg_top = float(peg_top)
        self.home = np.asarray(home, dtype=float)
        self.pegs = pegs or []
        self.name = "pick"
        self._changed = False
        self.ep = None
        self.q_home = None
        self.ledger_ = {"stages": [], "grasps": [], "lost": 0, "looks": [], "hole": None, "inserts": [], "jams": 0,
                        "rehandoffs": 0, "field_closes": 0, "wrong_end_opens": 0, "fallbacks": [], "errors": []}
        self.stage_start = 0
        self.closed_run = 0
        self.close_p = None
        self.close_yaw = None
        self.hover = 0
        self.rejects = 0
        self.level = 0
        self.H = None                    # TCP at our grasp closure
        self.grasp_along = 0.0
        self.yaw_o = None
        self.sigma_o = float(ev.get("sigma_e") or 1.0)
        self.dyaw = 0.0                  # measured peg axis minus hand x (deg)
        self.hole = None
        self.target = None
        self.bias = np.zeros(3)
        self.tries = 0
        self.push_k = 0.0
        self.progress = []
        self.views = []
        self.hold_steps = 0
        self.lost_run = 0
        self.deeper = False
        self.arrived = None
        self.look_turn = look_turn
        self._look_choice = None
        self.offset = (0.0, 0.0, 0.0)
        self.phase, self.phase_t, self.back_to, self.face = "push", 0, 0.0, None
        self.yaw0 = 0.0
        self.bad_grasps = 0
        self.high_closes = 0
        self.pick_yaw = None
        self.slide_search, self.slid = slide_search, False
        self.slide_theta, self.slide_face, self.slide_base = 0.0, 0.0, (0.0, 0.0, 0.0)
        self.release = 0
        self._stage = self._build()

    # ------------------------------------------------------------------ helpers
    def _err(self, where):
        tb = traceback.format_exc()
        self.ledger_["errors"].append(f"{where}: {tb[-300:]}")
        self.log(f"field error in {where} (continuing): {tb[-400:]}")

    def _set(self, name, o, why=""):
        self.ledger_["stages"].append([int(o.step), name, why])
        self.log(f"  step {o.step}: {self.name} -> {name}" + (f" ({why})" if why else ""))
        self.name = name
        self.stage_start = int(o.step)
        self._changed = True
        self._stage = self._build()

    def remaining(self, o):
        return self.step_limit - int(o.step)

    def _box_axes(self):
        a = np.asarray(self.box["axis"], dtype=float)[:2]
        a = a / (np.linalg.norm(a) + 1e-9)
        return np.asarray(self.box["centre"], dtype=float)[:2], a, np.array([-a[1], a[0]])

    def _s(self):
        """+1 if the entrance is on the box's +axis side (the axis has a +y component; 'left' = hand at larger y)."""
        return -1.0 if self.side == "right" else 1.0

    def _insert_yaw(self):
        """Hand yaw (deg) that makes the held peg's insert end point along the push direction."""
        _, a, _ = self._box_axes()
        d = self.sigma_o * (-self._s() * a)
        return wrap(float(np.degrees(np.arctan2(d[1], d[0]))) - self.dyaw)

    def _look_yaw(self, o):
        """Hand yaw at the look pose. The wrist camera sits 4.65 cm along hand +x (and 6.7 cm up): at the insert yaw
        the held peg or the hand lies between the camera and the entrance face (sigma +1: the face is seen at ~28
        deg from the nadir, the peg tip ends at ~27 deg; fake-Plus check: across errors up to +2.3 mm, against
        +-0.9 mm turned), so the hand looks turned by 90 deg (the side nearer the current yaw) and turns to the
        insert yaw on the way down."""
        y = self._insert_yaw()
        if not self.look_turn:
            return y
        now = float(np.degrees(o.rpy[2])) if self._look_choice is None else self._look_choice
        if self._look_choice is None:
            self._look_choice = min((wrap(y + 90.0), wrap(y - 90.0)), key=lambda c: abs(wrap(c - now)))
        return self._look_choice

    def _orient(self, yaw):
        if self.ep is not None:
            self.ep.home_quat = quat_yaw(yaw)
            self.ep.restore_orientation = True

    def _keep(self):
        if self.ep is not None:
            self.ep.restore_orientation = False

    def _home_orient(self):
        if self.ep is not None:
            if self.q_home is None:
                self.q_home = np.array(self.ep.home_quat, dtype=float).copy()
            self.ep.home_quat = self.q_home.copy()
            self.ep.restore_orientation = True

    def _channel(self, o, goal, name, n=4, step=MOVE_STEP, grip=-1.0):
        """Field motion toward `goal`: n positions of the bounded descent of a channel stage (empty workspace)."""
        goal = np.asarray(goal, dtype=float)
        if np.linalg.norm(o.p - goal) < 0.001:
            pts = [goal.copy() for _ in range(n)]
        else:
            st = Stage(name, goal, [0.06] * 3, Workspace(goal, 0.0, 0.0), [], gripper=grip)
            path, _ = correction_path(st, o.p, n, max_step=step, budget=n * step)
            pts = [np.asarray(p, float) for p in path] or [goal.copy()]
        return {"name": name, "points": pts, "grippers": [grip] * len(pts)}

    def _turn_toward(self, o, target_yaw):
        """Advance the orientation target toward `target_yaw`, turning in the direction that keeps the wrist joint in
        range (hand pointing down: a hand yaw of +c is a q7 change of -c). Returns the remaining turn (deg)."""
        now = float(np.degrees(o.rpy[2]))
        d = wrap(target_yaw - now)
        cands = [d, d - 360.0 if d > 0 else d + 360.0]
        ok = [c for c in cands if abs(float(o.q[6]) - np.radians(c)) < Q7_LIMIT] or [d]
        d = min(ok, key=abs)
        self._orient(now + float(np.clip(d, -TURN_PER_PLAN, TURN_PER_PLAN)))
        return d

    # ------------------------------------------------------------------ field construction
    def _build(self) -> Stage:
        if self.name == "pick":
            goal = self.G + np.array([0.0, 0.0, APPROACH])
            ie = self.G[:2] + self.e_ins * 0.05
            bumps = [Bump("insert_end", np.array([ie[0], ie[1], 0.011]), np.array([0.03, 0.03, 0.07]))]
            for k, pg in enumerate(self.pegs):
                if min(np.linalg.norm(np.asarray(e)[:2] - self.G[:2]) for e in pg["ends"]) < 0.035:
                    continue
                for j, e in enumerate(pg["ends"]):
                    bumps.append(Bump(f"peg{k}_{j}", np.array([e[0], e[1], 0.011]), np.array([0.03, 0.03, 0.07])))
            if self.box is not None:
                c = self.box["centre"]
                bumps.append(Bump("box", np.array([c[0], c[1], 0.04]), np.array([0.065, 0.065, 0.09])))
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, R_PICK, 0.30, guard=0.5), bumps, prompt=self.prompt,
                         gripper=1.0)
        if self.name == "insert" and self.insert_by == "policy" and self.target is not None:
            return self._corridor()
        g = self.home if self.target is None else self.target["S"]
        return Stage(self.name, np.asarray(g, float), [0.06] * 3, Workspace(np.asarray(g, float), 0.0, 0.0), [],
                     prompt=self.prompt, gripper=-1.0)

    def _corridor(self):
        from tasks.insertpeg import AxisStage, AxisWorkspace
        _, a, _ = self._box_axes()
        u = self._s() * a                         # out of the box on the entrance side
        return AxisStage("insert", np.asarray(self.target["end"]), [0.0015, 0.15, 0.0015],
                         AxisWorkspace(np.asarray(self.target["axis_c"]), u, (0.04, 0.30), 0.0025,
                                       float(self.target["S"][2]) + 0.003),
                         [], prompt=self.prompt, gripper=-1.0)

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def ledger(self) -> dict:
        led = dict(self.ledger_)
        tg = {}
        for k, v in (self.target or {}).items():
            tg[k] = np.round(np.asarray(v, float), 4).tolist() if not isinstance(v, (str, float, int)) else v
        led.update(stage=self.name, level=self.level, dyaw=round(self.dyaw, 2), sigma_o=self.sigma_o, target=tg,
                   grasp=None if self.H is None else np.round(self.H, 4).tolist(), tries=self.tries,
                   bias=np.round(self.bias, 4).tolist())
        return led

    def on_decision(self, dec):
        if self.name == "pick" and not dec.get("accept", True) and not dec.get("inside_workspace", False):
            self.rejects += 1

    def gripper(self, o, cmd):
        try:
            if self.name != "pick":
                return -1.0
            if cmd < 0 and o.p[2] < CLOSE_Z and o.finger > 0.036:
                rel = o.p[:2] - self.G[:2]
                along, across = float(rel @ self.e_ins), float(rel @ self.n_ins)
                if not (ALONG_OK[0] <= along <= ALONG_OK[1]) or abs(across) > ACROSS_OK:
                    self.ledger_["wrong_end_opens"] += 1
                    return 1.0
                if o.p[2] > max(float(self.G[2]), self.peg_top / 2) + HIGH_GRASP:
                    # a closure on the peg's top few mm (TCP well above the expert's grasp height): the peg hangs
                    # from a shallow grip and pivots on the hole's edge. Keep open; after a few such steps the
                    # field re-hands over at the expert's grasp pose (then closes itself).
                    self.high_closes += 1
                    self.ledger_["high_closes"] = self.high_closes
                    if self.high_closes % HIGH_STEPS == 0:
                        self.rejects += 3
                    return 1.0
            return cmd
        except Exception:
            self._err("gripper")
            return cmd

    # ------------------------------------------------------------------ predicates
    def update(self, o) -> list:
        ev = []
        try:
            self.trace({"step": int(o.step), "stage": self.name, "p": np.round(o.p, 4).tolist(),
                        "yaw": round(float(np.degrees(o.rpy[2])), 2), "q7": round(float(o.q[6]), 3),
                        "finger": round(float(o.finger), 4), "cmd": o.cmd_gripper})
            if self.name == "pick":
                ws = self._stage.workspace
                self.hover = self.hover + 1 if ws.contains(o.p) and o.cmd_gripper > 0 else 0
                if o.cmd_gripper < 0 and o.finger < 0.036 and self.close_p is None:
                    self.close_p = o.p.copy()
                    self.close_yaw = float(np.degrees(o.rpy[2]))
                if o.cmd_gripper > 0:
                    self.close_p = None
                held = o.cmd_gripper < 0 and HOLD[0] < o.finger < HOLD[1]
                self.closed_run = self.closed_run + 1 if held else 0
                if self.closed_run >= 5 and o.finger > BAD_HOLD and self.close_p is not None and self.bad_grasps < BAD_GRASPS_MAX:
                    # a 2 cm square peg reads ~0.009; ~0.02 is the peg gripped across its diagonal (rolled 45 deg):
                    # it cannot enter the square hole. Release and grasp again (the field re-hands over).
                    self.bad_grasps += 1
                    self.ledger_.setdefault("bad_grasps", []).append({"step": int(o.step), "finger": round(float(o.finger), 4)})
                    ev.append(f"grasp with finger {o.finger:.4f} (peg gripped on its diagonal): release and grasp again")
                    self.closed_run, self.close_p = 0, None
                    self.release = 8
                    self.rejects = 99
                    if self.bad_grasps >= BAD_GRASPS_FIELD:
                        # the policy keeps rolling the peg (Plus s5-medium: 0.014, 0.022): the field closes at the
                        # expert's grasp pose and yaw (the next level of the pick ladder)
                        self.level = max(self.level, 1)
                    return ev
                if self.closed_run >= 5 and self.close_p is not None and self.close_p[2] < CLOSE_Z + 0.01:
                    rel = self.close_p[:2] - self.G[:2]
                    along, across = float(rel @ self.e_ins), float(rel @ self.n_ins)
                    self.H = self.close_p.copy()
                    self.yaw_o = self.close_yaw
                    hx = np.array([np.cos(np.radians(self.yaw_o)), np.sin(np.radians(self.yaw_o))])
                    self.sigma_o = 1.0 if float(hx @ self.e_ins) >= 0 else -1.0
                    self.dyaw = 0.0
                    self.grasp_along = along
                    self.ledger_["grasps"].append({"step": int(o.step), "p": np.round(self.H, 4).tolist(),
                                                   "yaw": round(self.yaw_o, 1), "along": round(along, 4),
                                                   "across": round(across, 4), "finger": round(float(o.finger), 4),
                                                   "by": "field" if self.level >= 2 else "policy"})
                    ev.append(f"grasp at {np.round(self.H, 3).tolist()} yaw {self.yaw_o:+.1f}: {along * 1000:+.1f} mm "
                              f"along the peg, {across * 1000:+.1f} mm across from the video's grasp point; finger "
                              f"{o.finger:.4f}; insert end on the {'+' if self.sigma_o > 0 else '-'}x side of the hand")
                    self._set("lift", o, "peg held")
                return ev
            self.lost_run = self.lost_run + 1 if o.finger < LOST_MAX else 0
            if self.lost_run >= 5:
                self.ledger_["lost"] += 1
                ev.append(f"peg lost: finger {o.finger:.4f} at {np.round(o.p, 3).tolist()}")
                self._relocalise(o)
                self.closed_run, self.close_p, self.level, self.rejects, self.hover = 0, None, 0, 0, 0
                self.lost_run = 0
                self._set("pick", o, "peg lost")
        except Exception:
            self._err("update")
        return ev

    def _relocalise(self, o):
        """After a drop: the peg nearest the drop point (depth); its end nearer the drop TCP is the grasp end."""
        try:
            from tools.insertpeg.plus_hole import pegs
            cands = []
            for dk, ek, kk in (("wrist_depth", "wrist_extrinsic", "wrist_K"), ("depth", "extrinsic", None)):
                d, E = getattr(o, dk, None), getattr(o, ek, None)
                if d is None or E is None:
                    continue
                cands += pegs(d, E, getattr(o, kk) if kk else None)
            cands = [c for c in cands if np.linalg.norm(np.asarray(c["centre"]) - o.p[:2]) < 0.25]
            if not cands:
                self.ledger_["fallbacks"].append("re-localisation: no peg seen; the video's grasp point")
                return
            pg = min(cands, key=lambda c: np.linalg.norm(np.asarray(c["centre"]) - o.p[:2]))
            e0, e1 = np.asarray(pg["ends"][0]), np.asarray(pg["ends"][1])
            g, i = (e0, e1) if np.linalg.norm(e0 - o.p[:2]) <= np.linalg.norm(e1 - o.p[:2]) else (e1, e0)
            self.G = np.array([g[0], g[1], self.G[2]])
            v = i - g
            self.e_ins = v / (np.linalg.norm(v) + 1e-9)
            self.n_ins = np.array([-self.e_ins[1], self.e_ins[0]])
            self.yaw_e = float(np.degrees(np.arctan2(self.e_ins[1], self.e_ins[0])))
            self.log(f"  peg re-localised: grasp end {np.round(self.G, 3).tolist()}, insert end {np.round(i, 3).tolist()}")
        except Exception:
            self._err("relocalise")

    def before_query(self, o) -> list:
        return []

    # ------------------------------------------------------------------ field primitives (forced plans)
    def forced_plan(self, o):
        """The field's plan of the current stage; after a transition the next stage plans at once (a field stage
        never hands the step to the policy by returning None, except pick and the policy insert)."""
        try:
            for _ in range(4):
                name = self.name
                plan = self._forced(o)
                if plan is not None or self.name == name:
                    return plan
            return None
        except Exception:
            self._err(f"forced_plan ({self.name})")
            return None

    def _forced(self, o):
        st = int(o.step) - self.stage_start
        if self.name == "pick":
            if self.release > 0:
                n = self.release
                self.release = 0
                up = o.p + np.array([0.0, 0.0, 0.04])
                return {"name": "release the badly gripped peg", "points": [o.p.copy()] * 4 + [up] * (n - 4),
                        "grippers": [1.0] * n}
            if self.level >= 1:
                self._orient(self.yaw_e if self.pick_yaw is None else self.pick_yaw)
            else:
                self._home_orient()
            return self._pick_recovery(o)
        if self.name == "lift":
            self._keep()
            if o.p[2] > self.carry_z - 0.008 or st > 40:
                self._measure_peg(o)
                self._set("carry", o, f"lifted to {o.p[2]:.3f}")
                return None
            return self._channel(o, [self.H[0], self.H[1], self.carry_z], "lift the held peg")
        if self.name == "carry":
            if self.box is None:
                self.ledger_["fallbacks"].append("no box: the policy inserts")
                self._set("policy", o, "no box")
                return None
            c, a, n = self._box_axes()
            left = self._turn_toward(o, self._look_yaw(o))
            look = np.array([*(c + a * self._s() * self.look_out), self.look_z])
            if abs(left) > 25 and o.p[2] < self.carry_z - 0.03:
                # turn only clear of the table and the other pegs
                return self._channel(o, np.array([o.p[0], o.p[1], self.carry_z]), "raise to turn the held peg")
            hi = max(self.carry_z, look[2])
            if np.linalg.norm(o.p[:2] - look[:2]) > 0.006:
                return self._channel(o, np.array([look[0], look[1], hi]), "carry to the look pose")
            if abs(o.p[2] - look[2]) > 0.004 or abs(left) > 1.0:
                return self._channel(o, look, "lower to the look pose", step=0.008)
            self.views = []
            self._set("look", o, "at the look pose")
            return None
        if self.name == "look":
            self._turn_toward(o, self._look_yaw(o))
            if st >= 2:
                self._measure_held(o)
                h = self._measure_hole(o)
                self.ledger_["looks"].append(None if h is None else {k: round(v, 4) if isinstance(v, float) else v
                                                                     for k, v in h.items()})
                if h is not None and self.peg_top - 0.0008 <= h["width"] <= HOLE_W[1]:
                    self.views.append(h)
            good = self._consistent(self.views)
            if len(good) >= LOOK_VIEWS or st >= LOOK_MAX:
                self._decide_hole(o, good)
                self._set("descend", o, f"hole from {len(good)} views")
                return None
            return {"name": "look at the hole", "points": [o.p.copy()] * 2, "grippers": [-1.0] * 2}
        if self.name == "descend":
            left = self._turn_toward(o, self.target["yaw"])
            S = self.target["S"]
            if abs(left) > 2.0:
                # finish the turn clear of the box before going down to the hole
                return self._channel(o, np.array([S[0], S[1], max(o.p[2], S[2] + 0.06)]), "turn above the standoff",
                                     step=0.01)
            if np.linalg.norm(o.p[:2] - S[:2]) > 0.004 and o.p[2] > S[2] + 0.02:
                return self._channel(o, np.array([S[0], S[1], max(o.p[2], S[2] + 0.03)]), "move above the standoff",
                                     step=0.01)
            err = S - o.p
            if np.linalg.norm(err) > 0.004 and self.arrived is None:
                return self._channel(o, S + self.bias, "lower to the standoff", step=0.008)
            if self.arrived is None:
                self.arrived = int(o.step)
            if np.linalg.norm(err) > ALIGN_TOL and int(o.step) - self.arrived < ALIGN_STEPS:
                self.bias = np.clip(self.bias + 0.6 * err, -0.006, 0.006)
                return self._channel(o, S + self.bias, "align at the standoff", step=0.003)
            if np.linalg.norm(err) > ALIGN_TOL:
                self.ledger_["fallbacks"].append(f"alignment error {np.round(err * 1000, 1).tolist()} mm after "
                                                 f"{ALIGN_STEPS} steps")
            self.arrived = None
            self.push_k = 0.0
            self.progress = []
            self.phase = "push"
            self._set("insert", o, f"aligned: error {np.round(err * 1000, 1).tolist()} mm, bias "
                                   f"{np.round(self.bias * 1000, 1).tolist()} mm")
            return None
        if self.name == "insert":
            self._turn_toward(o, self.target["yaw"])
            if self.insert_by == "policy":
                return self._policy_insert_guard(o)
            return self._push(o)
        if self.name == "hold":
            self._turn_toward(o, self.target["yaw"])
            self.hold_steps += 1
            if self.hold_steps > 20 and not self.deeper:
                self.deeper = True
                self.target["end"] = self._line_point(END_DEEPER)
                self._set("insert", o, "held without the episode ending: deeper")
                return None
            return {"name": "hold the inserted peg", "points": [self.target["end"] + self.bias] * 2, "grippers": [-1.0] * 2}
        return None

    def _consistent(self, views):
        if not views:
            return []
        ac = np.median([v["across"] for v in views])
        zc = np.median([v["z"] for v in views])
        return [v for v in views if abs(v["across"] - ac) < 0.003 and abs(v["z"] - zc) < 0.003]

    def _pick_recovery(self, o):
        st = int(o.step) - self.stage_start
        if self.hover > 160:
            self.hover = 0
            self.rejects += 2
        budget_short = int(o.step) > 0.35 * self.step_limit
        need = 2 if self.level == 0 else 3
        if self.rejects < need and not (budget_short and self.level < 2 and st > 60):
            return None
        self.rejects = 0
        from runtime import FIELD_CONTACT
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        self.stage_start = int(o.step)
        grasp = self.G.copy()
        above = self.G + np.array([0.0, 0.0, APPROACH])
        # the hand yaw of the video's grasp (or its 180 deg twin, whichever is nearer and keeps the wrist joint in
        # range); the hand waits above the grasp point until the turn (2 deg per action) is done: a closure at the
        # wrong yaw grips the peg across its corners (Plus s6-medium: 28 deg off, finger 0.0215)
        now = float(np.degrees(o.rpy[2]))
        cands = [self.yaw_e, wrap(self.yaw_e + 180.0)]
        ok = [c for c in cands if abs(float(o.q[6]) - np.radians(wrap(c - now))) < Q7_LIMIT] or cands
        self.pick_yaw = min(ok, key=lambda c: abs(wrap(c - now)))
        self._orient(self.pick_yaw)
        n_turn = int(abs(wrap(self.pick_yaw - now)) / 2.0) + 4
        from tasks.common import line
        up = np.array([o.p[0], o.p[1], max(o.p[2], above[2])])
        pts = line(o.p.copy(), up) + line(up, above) + [above.copy()] * n_turn + line(above, grasp, 0.008)
        if self.level == 1:
            self.ledger_["rehandoffs"] += 1
            return {"name": "re-handoff at the grasp pose", "points": pts + [grasp] * 6, "grippers": [1.0] * (len(pts) + 6)}
        self.ledger_["field_closes"] += 1
        return {"name": "field closes the gripper", "points": pts + [grasp] * 10, "grippers": [1.0] * len(pts) + [-1.0] * 10}

    def _measure_peg(self, o):
        try:
            from tools.insertpeg.plus_hole import peg_in_hand
            if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
                return
            r = peg_in_hand(o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None), o.p, float(o.rpy[2]))
            self.ledger_["peg_in_hand"] = None if r is None else {k: round(float(v), 4) for k, v in r.items()}
            if r is not None and abs(r["dyaw"]) < 10:
                self.dyaw = float(r["dyaw"])
                self.log(f"  step {o.step}: peg in the hand: {r['dyaw']:+.1f} deg from the hand axis, lateral "
                         f"{r['lateral'] * 1000:+.1f} mm ({r['n']} pts, long part on the {'+' if r['side'] > 0 else '-'}x side)")
        except Exception:
            self._err("measure_peg")

    def _measure_held(self, o):
        """The held peg from the wrist and the front depth (logged in the ledger, one entry per view)."""
        try:
            import os
            dd = os.environ.get("COMPASS_IP_DEBUG_DIR")
            if dd and not getattr(self, "_dumped", False):
                self._dumped = True
                np.savez_compressed(os.path.join(dd, "look_obs.npz"), depth=o.depth, extrinsic=o.extrinsic,
                                    wrist_depth=o.wrist_depth, wrist_extrinsic=o.wrist_extrinsic,
                                    wrist_K=np.asarray(o.wrist_K if o.wrist_K is not None else np.zeros((3, 3))), p=o.p, rpy=o.rpy,
                                    sigma=self.sigma_o, step=int(o.step), rgb=o.rgb, wrist=o.wrist)
            from tools.insertpeg.plus_hole import peg_held
            yaw = float(o.rpy[2])
            for cam, dk, ek, kk in (("wrist", "wrist_depth", "wrist_extrinsic", "wrist_K"), ("front", "depth", "extrinsic", None)):
                d, E = getattr(o, dk, None), getattr(o, ek, None)
                if d is None or E is None:
                    continue
                r = peg_held(d, E, getattr(o, kk) if kk else None, o.p, yaw, self.sigma_o)
                self.ledger_.setdefault("held", []).append({"step": int(o.step), "cam": cam, "tcp": np.round(o.p, 5).tolist(),
                                                           "yaw": round(float(np.degrees(yaw)), 3),
                                                           **({} if r is None else {k: round(v, 5) for k, v in r.items()})})
        except Exception:
            self._err("measure_held")

    def _held_summary(self):
        """The held peg relative to the TCP from the look views.

        Fake-Plus pool check (22 grasps, b4ecaec): the wrist depth gives the in-hand yaw within ~0.5 deg (worst 1.8)
        also when it sees only the grasp half (sigma -1, 17-20 mm of the peg past the fingers), while the front camera
        was off by up to 12 deg; the parallel jaws centre the peg (true lateral offset |0.3| mm, the wrist read up to
        -2 mm), so no lateral correction is applied. Height from the wrist (top +0.3 mm); pitch only from a span
        >= 3 cm. A yaw beyond KC_MAX is taken as a bad fit (0)."""
        hs = [h for h in self.ledger_.get("held", []) if "z0" in h]
        keys = ("z0", "kz", "c0", "kc", "a_max", "a_min")
        med = {}
        for cam in ("wrist", "front"):
            v = [h for h in hs if h["cam"] == cam]
            if len(v) >= 2:
                med[cam] = {k: float(np.median([h[k] for h in v])) for k in keys}
        kmax = float(np.tan(np.radians(KC_MAX)))
        if "wrist" in med:
            out = dict(med["wrist"], cam="wrist")
            out["z0"] -= 0.0003
            if out["a_max"] - out["a_min"] < 0.03:
                out["kz"] = 0.0              # grasp half only: no pitch extrapolation
                out["z0"] -= 0.0003
        elif "front" in med:
            out = dict(med["front"], cam="front")
            out["z0"] -= 0.0004
            out["kz"] = 0.0
        else:
            return None
        out["c0_seen"] = out["c0"]
        out["c0"] = 0.0
        if abs(out["kc"]) > kmax:
            # a large in-hand yaw is kept only when the other camera agrees (Plus s7-medium: wrist +8.0, front
            # +10.3..+11.2 deg; rejecting it left the tip ~10 mm off); a lone large fit is a bad fit (0)
            y = float(np.degrees(np.arctan(out["kc"])))
            other = med.get("front" if out["cam"] == "wrist" else "wrist")
            yo = None if other is None else float(np.degrees(np.arctan(other["kc"])))
            if yo is not None and abs(y) <= KC_AGREE_MAX and abs(yo - y) <= KC_AGREE:
                self.ledger_["fallbacks"].append(f"large in-hand yaw {y:+.1f} deg confirmed by the other camera ({yo:+.1f})")
            else:
                self.ledger_["fallbacks"].append(f"in-hand yaw {y:+.1f} deg from the {out['cam']} rejected "
                                                 f"(other camera {yo}): 0")
                out["kc"] = 0.0
        if out["a_max"] < 0.05:
            out["a_max"] = 0.0               # the insert tip is not seen
        return out

    def _measure_hole(self, o):
        try:
            from tools.insertpeg.plus_hole import hole_face
            if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
                return None
            h = hole_face(o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None), self.box, self._s(),
                          width=(self.peg_top - 0.0008, HOLE_W[1]))
            if h is not None and not (0.015 < h["z"] < float(self.box["top_z"]) - 0.012):
                return None
            return h
        except Exception:
            self._err("measure_hole")
            return None

    def _line_point(self, out):
        _, a, _ = self._box_axes()
        return np.array([*(np.asarray(self.target["axis_c"]) + a * self._s() * out), self.target["z"]])

    def _decide_hole(self, o, views):
        """The hole centre (face gap -> interior points -> the video's line -> box centre) and the insertion line."""
        c, a, n = self._box_axes()
        s = self._s()
        hl = float(self.box["half"][0])
        if views:
            across = float(np.median([h["across"] for h in views]))
            # centre height: the middle of the top and bottom edges when the bottom edge is seen consistently,
            # else the top edge minus half the width
            mids = [(h["top"] + h["bottom"]) / 2 for h in views
                    if h.get("bottom") is not None and self.peg_top - 0.001 < h["top"] - h["bottom"] < HOLE_W[1]]
            zc = float(np.median(mids)) if len(mids) >= 2 else float(np.median([h["z"] for h in views]))
            width = float(np.median([h["width"] for h in views]))
            how = "entrance face"
        else:
            h = None
            try:
                from tools.insertpeg.plus_hole import hole
                h = hole(o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None), self.box, side=s)
            except Exception:
                self._err("hole (interior)")
            if h is not None and HOLE_W[0] < h["width"] < HOLE_W[1]:
                across, zc, width, how = float(h["across"]), float(h["z"]), float(h["width"]), "interior points"
            elif self.ev.get("line"):
                F = np.asarray(self.ev["line"]["F"], float)
                across = float((F[:2] - c) @ n)
                zc = float(F[2]) - (float(self.ev["grasp"]["p"][2]) - self.peg_top / 2)
                width, how = 0.022, "the video's insertion line"
            else:
                across, zc, width, how = 0.0, float(self.box["top_z"]) / 2, 0.022, "the box centre"
            self.ledger_["fallbacks"].append(f"hole from {how}")
        across += self.across_bias
        zc += self.z_bias
        self.hole = {"across": across, "z": zc, "width": width, "how": how, "views": len(views)}
        self.ledger_["hole"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.hole.items()}
        # the held peg relative to the TCP: measured from above (wrist depth, else front depth) -> yaw, lateral offset,
        # height of the peg's centre near its tip, the tip itself; else the grasp model (TCP - peg centre at our grasp)
        hp = self._held_summary()
        tip = TIP - float(np.clip(self.grasp_along, -0.02, 0.02))
        dz = 0.0 if self.H is None else float(np.clip(self.H[2] - self.peg_top / 2, DZ_RANGE[0], DZ_RANGE[1]))
        lat = 0.0
        if hp is not None:
            if 0.06 <= hp["a_max"] <= 0.095:
                tip = hp["a_max"]
            a_ref = tip - 0.01
            dz = float(np.clip(-(hp["z0"] + hp["kz"] * a_ref - self.peg_top / 2), DZ_RANGE[0], DZ_RANGE[1]))
            lat = float(np.clip(hp["c0"] + hp["kc"] * 0.0, -0.006, 0.006))
            self.dyaw = float(np.clip(np.degrees(np.arctan(hp["kc"])), -10, 10))
            self.ledger_["held_used"] = {k: round(float(v), 5) for k, v in hp.items() if not isinstance(v, str)}
            self.ledger_["held_used"]["cam"] = hp["cam"]
        # the peg's axis runs at `lat` (hand y of the insert-side frame) from the TCP; at the insertion that direction
        # is -s * n in the box frame, so the TCP goes to hole across + s * lat
        axis_c = c + n * (across + s * lat)
        z = zc + dz
        S = np.array([*(axis_c + a * s * (hl + tip + self.standoff_gap)), z])
        end = np.array([*(axis_c + a * s * self.end_out), z])
        self.target = {"S": S, "u": -s * a, "end": end, "axis_c": axis_c, "tip": tip, "yaw": self._insert_yaw(),
                       "z": z, "face": hl + tip}
        self.yaw0 = self.target["yaw"]
        self.log(f"  step {o.step}: hole ({how}, {len(views)} views): across {across * 1000:+.1f} mm, centre z "
                 f"{zc * 1000:.1f} mm, width {width * 1000:.1f} mm; TCP line z {z * 1000:.1f} mm, standoff "
                 f"{np.round(S, 4).tolist()}, end {np.round(end, 4).tolist()}, hand yaw {self.target['yaw']:+.1f} "
                 f"(peg {self.dyaw:+.2f} deg in the hand, lateral {lat * 1000:+.2f} mm, TCP - peg centre {dz * 1000:+.2f} mm, "
                 f"tip {tip * 1000:.1f} mm, from {hp['cam'] if hp else 'the grasp model'}; sigma {self.sigma_o:+.0f})")

    def _line(self):
        """Current insertion line with the search offset: (S, u, end, n)."""
        _, _, n = self._box_axes()
        da, dz, dyaw = self.offset
        d = np.array([*(n * da), dz]) + self.bias
        return self.target["S"] + d, np.asarray(self.target["u"]), self.target["end"] + d, n

    def _push(self, o):
        """Stroke along the hole axis (channel stage whose goal leads the measured TCP by at most LEAD_MAX). A jam
        (no progress while the goal leads) starts a local search: back off BACKOFF along the line, move to the next
        offset of SEARCH (across, z, yaw) and push again; far from the face the stroke is fast."""
        S, u, end, n = self._line()
        L = float((end - S)[:2] @ u)
        prog = float((o.p - S)[:2] @ u)
        self.progress.append(prog)
        if self.phase == "back":
            if prog <= self.back_to + 0.0015 or int(o.step) - self.phase_t > 6:
                self.phase, self.phase_t, self.progress = "push", int(o.step), []
            else:
                goal = S.copy()
                goal[:2] = S[:2] + u * self.back_to
                return self._channel(o, goal, "back off from the jam", step=0.003)
        if prog >= L - 0.002:
            self.ledger_["inserts"].append({"step": int(o.step), "result": "depth reached", "progress": round(prog, 4),
                                            "offset": [round(x, 5) for x in self.offset]})
            self.hold_steps = 0
            self._set("hold", o, f"pushed {prog * 1000:.1f} mm")
            return None
        jam = len(self.progress) > JAM_STEPS and self.progress[-1] - self.progress[-JAM_STEPS] < JAM_PROGRESS \
            and self.push_k - prog > 0.002
        if self.phase == "slide":
            plan = self._slide(o, prog)
            if plan is not None:
                return plan
        if jam:
            self.ledger_["jams"] += 1
            self.face = prog if self.face is None else min(self.face, prog)
            if self.slide_search and not self.slid and self.remaining(o) > 60 and prog < L - 0.02:
                self.slid = True
                self.slide_theta, self.slide_face, self.slide_base = 0.0, prog, self.offset
                self.phase, self.phase_t = "slide", int(o.step)
                self.ledger_["inserts"].append({"step": int(o.step), "result": "jam: slide search", "progress": round(prog, 4)})
                self.log(f"  step {o.step}: jam at {prog * 1000:.1f} mm: slide search on the face (press "
                         f"{SLIDE_PRESS * 1000:.1f} mm, spiral to {SLIDE_R * 1000:.1f} mm)")
                plan = self._slide(o, prog)
                if plan is not None:
                    return plan
            self.ledger_["inserts"].append({"step": int(o.step), "result": "jam", "progress": round(prog, 4),
                                            "offset": [round(x, 5) for x in self.offset], "tcp": np.round(o.p, 4).tolist()})
            if self.remaining(o) > SEARCH_MIN_STEPS and self.tries + 1 < len(SEARCH):
                self.tries += 1
                da, dz, dy = SEARCH[self.tries]
                self.offset = (da, dz, dy)
                self.target["yaw"] = self.yaw0 + dy
                self.back_to = max(0.0, prog - BACKOFF)
                self.phase, self.phase_t = "back", int(o.step)
                self.push_k = self.back_to
                self.log(f"  step {o.step}: jam at {prog * 1000:.1f} mm: search {self.tries} offset across "
                         f"{da * 1000:+.2f} mm, z {dz * 1000:+.2f} mm, yaw {dy:+.2f} deg")
                return self._push(o)
            self.progress = []
            self.ledger_["fallbacks"].append("jam with the search exhausted: keep pushing")
        near = self.standoff_gap - 0.008 if self.face is None else self.face - 0.004
        speed = PUSH_FAST if prog < near else self.push_slow
        self.push_k = min(max(self.push_k, prog) + 4 * speed, prog + LEAD_MAX, L)
        goal = S.copy()
        goal[:2] = S[:2] + u * self.push_k
        return self._channel(o, goal, "push the peg into the hole (empty workspace)", step=speed + 0.0005)

    def _slide(self, o, prog):
        """Slide search: the peg tip pressed lightly (SLIDE_PRESS past the face contact) on the entrance face, its
        offset (across, z) following a spiral of pitch SLIDE_PITCH; the tip falls into the hole where it overlaps
        it (progress past the face). Ends with the offset kept (entered) or, past SLIDE_R, the grid search.
        Returns a plan, or None to fall through to the push."""
        if prog > self.slide_face + SLIDE_ENTER:
            self.phase, self.phase_t, self.progress = "push", int(o.step), []
            self.push_k = prog
            self.ledger_["inserts"].append({"step": int(o.step), "result": "slide: entered", "progress": round(prog, 4),
                                            "offset": [round(x, 5) for x in self.offset]})
            self.log(f"  step {o.step}: slide search entered at {prog * 1000:.1f} mm, offset across "
                     f"{self.offset[0] * 1000:+.2f} mm, z {self.offset[1] * 1000:+.2f} mm")
            return None
        pts = []
        da0, dz0, dy0 = self.slide_base
        for _ in range(4):
            r = SLIDE_PITCH * self.slide_theta / (2 * np.pi)
            self.slide_theta += SLIDE_DS / max(r, SLIDE_PITCH)
            r = SLIDE_PITCH * self.slide_theta / (2 * np.pi)
            if r > SLIDE_R:
                self.phase, self.phase_t, self.progress = "push", int(o.step), []
                self.offset = self.slide_base
                self.ledger_["inserts"].append({"step": int(o.step), "result": "slide: not found", "progress": round(prog, 4)})
                self.ledger_["fallbacks"].append("slide search found no opening: grid search")
                return None
            self.offset = (da0 + r * np.cos(self.slide_theta), dz0 + r * np.sin(self.slide_theta), dy0)
            S, u, _, _ = self._line()
            g = S.copy()
            g[:2] = S[:2] + u * (self.slide_face + SLIDE_PRESS)
            pts.append(g)
        return {"name": "slide the peg tip on the entrance face (empty workspace)", "points": pts,
                "grippers": [-1.0] * len(pts)}

    def _policy_insert_guard(self, o):
        """Policy insert: the corridor workspace does the work; the field only ends the stage."""
        S, u = self.target["S"], np.asarray(self.target["u"])
        prog = float((o.p - S)[:2] @ u)
        self.progress.append(prog)
        st = int(o.step) - self.stage_start
        if st > 120 and self.progress[-1] - self.progress[max(0, len(self.progress) - 60)] < 0.003:
            self.ledger_["inserts"].append({"step": int(o.step), "result": "policy stalled", "progress": round(prog, 4)})
            self.insert_by = "field"
            self.ledger_["fallbacks"].append("policy insert stalled: field stroke")
            self._retry(o, "policy stalled")
        return None

    def _retry(self, o, why):
        """Back to the standoff with the next offset of the hole centre (across, z)."""
        prev = OFFSETS[min(self.tries, len(OFFSETS) - 1)]
        self.tries += 1
        cur = OFFSETS[min(self.tries, len(OFFSETS) - 1)]
        self.log(f"  step {o.step}: insertion retry {self.tries} (offset across {cur[0] * 1000:+.1f} mm, z "
                 f"{cur[1] * 1000:+.1f} mm): {why}")
        _, _, n = self._box_axes()
        delta = np.array([*(n * (cur[0] - prev[0])), cur[1] - prev[1]])
        for k in ("S", "end"):
            self.target[k] = self.target[k] + delta
        self.target["axis_c"] = np.asarray(self.target["axis_c"]) + n * (cur[0] - prev[0])
        self.target["z"] = float(self.target["z"] + cur[1] - prev[1])
        if self.ledger_["inserts"]:
            self.ledger_["inserts"][-1]["retry"] = self.tries
        self.progress = []
        self._set("descend", o, why)
