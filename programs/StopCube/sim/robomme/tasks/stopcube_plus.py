"""Task field for RoboMME-Plus StopCube (COMPASS2): press the button so that the moving cube stops on the target
just as it reaches it for the k-th time.

Plus patterns (from the three Plus demonstrations, README_OPERATOR.md; no Plus code read):
  - the cube runs round a closed path through the target: a loop with the target on one side (easy, one visit per
    ~55-step lap, the far side 6 cm from the target), a 6 cm circle (medium, one visit per ~18 steps), a figure
    eight centred on the target (hard, two visits per ~55-61-step lap); the lap duration changes from lap to lap
    (medium: 1.8-2.5 cm/step), so the visit interval is not constant (hard 26-29.5 steps, medium 18-19);
  - higher visit counts (fifth, ninth); visits count from the first execution frame (medium: visits at steps 9,
    27, 45, 64, the press at 82 is the fifth);
  - the button is anywhere on the robot's side of the table ((-0.15, 0.26), (-0.30, -0.30), (-0.35, 0.19)); cube
    colour and target ring colour vary (blue ring on hard);
  - expert pattern: move over the button (~35 steps), remain static at ~0.11 m, press; the press registers with the
    cube 0.9-4.5 cm before the target centre on its k-th approach;
  - short step limits (325-578): a late press cannot be recovered.

Compiled decision (one model call on the reset frame, skills/sim/robomme/stopcube/plus/compile_prompt.md):
  {"button": id, "cube": id, "target": id, "visit": k, "notes": str} (front region ids). The mechanical
  cross-check (tools/stopcube/plus_check.py) reads k from the ordinal word and binds the regions by geometry and
  colour; a disagreement goes to the model once more. The field re-binds at run time without model calls: the
  target centre is the pixel-weighted centre of all low disk regions next to the compiled one; the cube is the
  raised blob that MOVES in the first frames (a compiled cube that stays still while another blob moves is a premise
  break: the moving blob is used).

Runtime perception (front RGB-D, every step, no model calls):
  - cube tracker: blobs of front-depth pixels in the cube-top height band (measured from the cube's reset region),
    away from the button and from the gripper while it is low; the blob nearest to the predicted position;
  - visit counter (tasks/plus_passes.PassCounter): the closest approach to the target centre between consecutive
    measurements (segment test, so a fast cube between two frames still counts); a visit is an approach closer than
    VISIT_R after the cube has been farther than VISIT_OUT since the last visit; counted from the first frame on
    (the reset frame included), while the arm still moves;
  - predictor (tasks/plus_passes.PathTrack): (a) path memory, any path shape: the current position and one ~5 cm
    of path earlier are matched to the latest earlier pass along the same stretch; the time that pass then needed
    to its next visit, scaled by the ratio of the two passes' durations (median of the last 3), predicts the next
    visit; (b) a quadratic fit of the last measurements (short horizon, and when there is no earlier pass);
    (c) far horizon: the k-th visit from the measured visit intervals.

Stages (empty policy workspace in every stage: the field moves and presses; the press is the degenerate contact
case the rules allow, as in Compass1's empty-W_k StopCube setting and the PickHighlight final press):
  prepare : the field moves the closed gripper over the button to the expert's waiting height (hover_z);
  wait    : remain static there (expert pattern) while visits are counted;
  ready   : right after visit k-1 (or `pre_lead` steps before the predicted k-th visit): down to the
            pre-contact pose (pre_dz over the cap) and hold;
  push    : when the prediction puts the k-th closest approach `lat` steps ahead (plus the extra steps the TCP
            needs from its height and lateral distance, minus the aim lead): the push (1.2 cm per step to cap
            top - 10 mm), which registers `lat` steps later;
  done    : after the press: hold and lift slightly.
Every wait is bounded by the episode's step limit (the stages never wait for a visit beyond it), and an exception
anywhere hands the episode to the policy with the task prompt (plus_fallback.SafeTask, in the runner).
Stage ledger: visit k, visits (step, distance), intervals, predictions, the push, the press, premise breaks.
"""
from __future__ import annotations

import math
import re

import numpy as np

from field import Stage, Workspace, correction_path
from perception import backproject
from tasks.plus_passes import PassCounter, PathTrack

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
            "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20}

VISIT_R = 0.035        # m: an approach closer than this to the target centre is a visit (demos: on-target approaches
                       # 0.000-0.013 m, the easy loop's far side 0.062 m from the target is not a visit)
VISIT_OUT = 0.045      # m: the cube must have been farther than this since the last visit before the next one counts
BTN_CLEAR = 0.05       # m: pixels this close (xy) to the button are not the cube
TCP_CLEAR = 0.05       # m: pixels this close (xy) to the TCP are not the cube while the TCP is low
GATE = 0.10            # m: largest jump of the cube between two measurements (plus its speed times the gap)
MIN_PIX = 6
SUCCESS_R = 0.06       # m: the evaluator's on-target radius (original RoboMME; the Plus README adds no other rule)


def parse_visit(instruction: str):
    """Read the visit number k from the ordinal word of the instruction (or a digit), or None."""
    s = instruction.lower()
    for w, k in sorted(ORDINALS.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{w}\b", s):
            return k
    m = re.search(r"\b(\d+)(st|nd|rd|th)\b", s)
    return int(m.group(1)) if m else None


def _line(a, b, step):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = max(int(math.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * i / n for i in range(1, n + 1)]


def bind_scene(regions, compiled=None):
    """Target, cube and button from the region table (compiled ids first, geometry for what is missing).

    Returns:
        dict with target (xy centre, pixel-weighted over the low disk regions around it, top z), cube (xy, top z),
        button (xyz top centre), ids and checks (differences between the compiled ids and the geometry).
    """
    by = {r["id"]: r for r in regions}
    checks = []
    lows = [r for r in regions if r["top_z"] < 0.026 and max(r["half_extent"][:2]) > 0.010]
    smalls = [r for r in regions if 0.022 < r["top_z"] < 0.060 and max(r["half_extent"][:2]) < 0.040]

    def grey(r):
        c = np.asarray(r.get("rgb", [128, 128, 128]), dtype=float)
        return float(c.max() - c.min()) < 40 or r.get("colour") in ("grey", "white", "black")

    comp = compiled or {}
    tgt = by.get(comp.get("target"))
    if tgt is None or tgt["top_z"] >= 0.03:
        if tgt is not None:
            checks.append(f"target id {tgt['id']} is not a low disk (top {tgt['top_z']:.3f})")
        tgt = max(lows, key=lambda r: r["n_pixels"]) if lows else None
    btn = by.get(comp.get("button"))
    cube = by.get(comp.get("cube"))
    rest = [r for r in smalls if r is not btn and r is not cube]
    if btn is None:
        cands = [r for r in smalls if r is not cube]
        g = [r for r in cands if grey(r)] or cands
        btn = max(g, key=lambda r: r["top_z"]) if g else None
        checks.append(f"button bound by geometry: {btn['id'] if btn else None}")
    if cube is None:
        cands = [r for r in smalls if r is not btn]
        c = [r for r in cands if not grey(r)] or cands
        if tgt is not None and c:
            tc = np.asarray(tgt["centre"][:2])
            c.sort(key=lambda r: np.linalg.norm(np.asarray(r["centre"][:2]) - tc))
        cube = c[0] if c else None
        checks.append(f"cube bound by geometry: {cube['id'] if cube else None}")
    hidden = False
    if tgt is None and btn is not None and cube is not None:
        # no disk in sight: the cube covers the target at reset (it starts on it); the cube's centre stands in
        # for the target until the field re-measures the disk from depth once the cube has left it
        tgt, hidden = cube, True
        checks.append(f"target hidden under the cube (region {cube['id']}): provisional centre, re-measured later")
    if tgt is None or btn is None:
        raise RuntimeError("StopCube Plus: no target or no button in the region table")
    tc = np.asarray(tgt["centre"][:2], dtype=float)
    near = [] if hidden else [r for r in lows if np.linalg.norm(np.asarray(r["centre"][:2]) - tc) < 0.045]
    w = np.array([r["n_pixels"] for r in near], dtype=float)
    t_xy = (np.array([r["centre"][:2] for r in near]) * w[:, None]).sum(0) / w.sum() if near else tc
    out = {"target": [float(t_xy[0]), float(t_xy[1])], "target_top": 0.020 if hidden else float(tgt["top_z"]),
           "target_hidden": hidden,
           "button": [float(v) for v in btn["centre"][:2]] + [float(btn["top_z"])],
           "cube": [float(v) for v in cube["centre"][:2]] if cube else None,
           "cube_top": float(cube["top_z"]) if cube else 0.032,
           "others": [[float(v) for v in r["centre"][:2]] for r in rest],
           "ids": {"target": tgt["id"], "button": btn["id"], "cube": cube["id"] if cube else None},
           "checks": checks}
    return out


class CubeTracker(PathTrack):
    """Track the moving cube on the table from the front RGB-D frame (no simulator state)."""

    def __init__(self, scene):
        super().__init__()
        self.button = np.asarray(scene["button"][:2], dtype=float)
        top = scene.get("cube_top") or 0.032
        self.band = (max(top - 0.012, 0.019), top + 0.012)
        self.pos = np.asarray(scene["cube"], dtype=float) if scene.get("cube") is not None else None
        self.obs = []            # (step, x, y)
        self.vel = np.zeros(2)
        self.last_step = None
        self.misses = 0
        self.max_gap = 0
        self.moving_blob = None  # first blob seen moving (premise: the cube is the blob that moves)
        self.blobs0 = None

    def blobs(self, o):
        from scipy import ndimage
        if o.depth is None:
            return []
        w = backproject(o.depth, o.extrinsic)
        z = w[..., 2]
        m = np.isfinite(z) & (z > self.band[0]) & (z < self.band[1])
        m &= np.linalg.norm(w[..., :2] - self.button, axis=-1) > BTN_CLEAR
        if o.p[2] < 0.20:
            m &= np.linalg.norm(w[..., :2] - np.asarray(o.p[:2]), axis=-1) > TCP_CLEAR
        m &= (w[..., 0] > -0.45) & (w[..., 0] < 0.40) & (np.abs(w[..., 1]) < 0.50)
        lab, n = ndimage.label(m)
        out = []
        for i in range(1, n + 1):
            sel = lab == i
            k = int(sel.sum())
            if k < MIN_PIX:
                continue
            xy = np.nanmean(w[sel][:, :2], axis=0)
            out.append((xy, k))
        return out

    def observe(self, o):
        """Measure the cube in one frame; return its xy or None."""
        bl = self.blobs(o)
        step = int(o.step)
        if self.blobs0 is None:
            self.blobs0 = [b[0] for b in bl]
        if self.pos is None:
            if not bl:
                return None
            self.pos = max(bl, key=lambda b: b[1])[0]
        gap = 1 if self.last_step is None else max(step - self.last_step, 1)
        pred = self.pos + self.vel * gap
        best, bd = None, 1e9
        for xy, k in bl:
            d = float(np.linalg.norm(xy - pred))
            if d < bd:
                best, bd = xy, d
        lim = GATE + 0.03 * gap
        if best is None or bd > lim:
            self.misses += 1
            return None
        if self.last_step is not None:
            v = (best - self.pos) / gap
            self.vel = v if gap <= 3 else 0.5 * v
            self.max_gap = max(self.max_gap, gap)
        self.pos = best
        self.last_step = step
        self.obs.append((step, float(best[0]), float(best[1])))
        return best

    def rebind(self, xy):
        self.pos = np.asarray(xy, dtype=float)
        self.vel = np.zeros(2)
        self.obs = []
        self.last_step = None


class StopCubePlusField:
    """Task field of RoboMME-Plus StopCube (see the module docstring)."""

    def __init__(self, compiled: dict, regions: list, instruction: str, step_limit: int | None = None, log=None,
                 trace=None, hover_z: float = 0.11, pre_dz: float = 0.016, pre_lead: int = 16, lat: float = 3.0,
                 aim_cm: float = 1.5, push_step: float = 0.012, push_depth: float = 0.010, approach_step: float = 0.025,
                 visit_r: float = VISIT_R, prompt: str | None = None):
        self.instruction = instruction
        self.log = log or (lambda m: None)
        self.trace = trace
        self.step_limit = int(step_limit) if step_limit else None
        self.checks = []
        k_rule = parse_visit(instruction)
        k = compiled.get("visit")
        if k is None or not isinstance(k, (int, float)) or int(k) < 1:
            k = k_rule
            self.checks.append(f"visit: no model value, rule {k_rule} used")
        elif k_rule is not None and int(k) != k_rule:
            self.checks.append(f"visit: model {k} disagrees with the ordinal word {k_rule} (model used)")
        if k is None:
            raise RuntimeError("StopCube Plus: no visit number")
        self.k = int(k)
        self.scene = bind_scene(regions, compiled)
        self.checks += self.scene["checks"]
        self.target = np.asarray(self.scene["target"], dtype=float)
        b = self.scene["button"]
        self.button = np.asarray(b, dtype=float)
        self.cap_top = float(b[2])
        self.hover = np.array([b[0], b[1], max(hover_z, self.cap_top + 0.06)])
        self.pre = np.array([b[0], b[1], self.cap_top + pre_dz])
        self.push_z = self.cap_top - push_depth
        self.press_z = self.cap_top + 0.002       # TCP height at which a press registers (Compass1 calibration:
                                                  # registers at z <= 0.0372, never >= 0.0398, cap top 0.034)
        self.pre_lead, self.lat, self.aim_cm = int(pre_lead), float(lat), float(aim_cm)
        self.push_step, self.approach_step, self.visit_r = push_step, approach_step, visit_r
        self.prompt = prompt or instruction
        self.tracker = CubeTracker(self.scene)
        self.counter = PassCounter(self.target, r_visit=visit_r, r_out=VISIT_OUT)   # visits: (time, distance)
        self.premise = {"breaks": [], "rebinds": 0}
        self.pushes, self.press = [], None
        self.pred_log = []
        self.name = "prepare"
        self._changed = True
        self._stage = self._build()
        self.events_pending = []
        self.moved = {}           # blob motion check for the cube premise
        self._first_xy = None
        self.t_k_est = None
        self._target_refined = False

    # ------------------------------------------------------------------ stages
    def _build(self):
        goal = {"prepare": self.hover, "wait": self.hover, "ready": self.pre, "push": self.pre,
                "done": self.hover}.get(self.name, self.hover)
        return Stage(self.name, goal, [0.03] * 3, Workspace(goal, 0.0, 0.0), [], prompt=self.prompt, gripper=-1.0)

    def _go(self, name):
        self.name, self._changed = name, True
        self._stage = self._build()

    def stage(self):
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def before_query(self, o):
        return []

    def on_decision(self, dec):
        pass

    def gripper(self, o, cmd):
        return -1.0

    # ------------------------------------------------------------------ perception
    def _count(self, step, xy, ev):
        """Visit counter (tasks/plus_passes.PassCounter) on the segment from the previous measurement to this one."""
        v = self.counter.add(step, xy)
        if v is None:
            return
        iv = self.intervals()
        ev.append(f"visit {len(self.visits)} at step {v[0]:.1f} (closest {v[1]:.3f} m"
                  + (f", interval {iv[-1]:.1f}" if iv else "") + f"; requested {self.k})")
        if len(self.visits) == self.k and self.press is None and self.name != "push":
            self.premise["breaks"].append({"step": step, "kind": "requested visit passed without a press"})
            ev.append("premise: the requested visit passed without a press")

    @property
    def visits(self):
        return self.counter.visits

    @property
    def near_misses(self):
        return self.counter.near_misses

    def intervals(self):
        return self.counter.intervals()

    def predict_k(self, now):
        """Far-horizon estimate of the k-th visit time from the visit intervals, or None."""
        c = len(self.visits)
        if c >= self.k:
            return None
        iv = self.intervals()
        if not iv:
            return None
        I = float(np.mean(iv[-3:]))
        return self.visits[-1][0] + (self.k - c) * I

    def _cube_premise(self, o, ev):
        """The cube is the blob that moves: rebind once if the compiled cube stays still while another blob moves."""
        if o.step > 40 or self.premise["rebinds"] or self.tracker.blobs0 is None:
            return
        if self._first_xy is None and self.tracker.obs:
            self._first_xy = np.array(self.tracker.obs[0][1:])
        if o.step < 6:
            return
        tr = self.tracker
        if tr.obs and np.linalg.norm(np.array(tr.obs[-1][1:]) - self._first_xy) > 0.02:
            return                                  # the tracked blob moves: premise holds
        bl = tr.blobs(o)
        for xy, k in bl:
            if all(np.linalg.norm(xy - b0) > 0.03 for b0 in tr.blobs0) and np.linalg.norm(xy - tr.pos) > 0.04:
                self.premise["breaks"].append({"step": int(o.step), "kind": "cube does not move; another blob does",
                                               "from": np.round(tr.pos, 3).tolist(), "to": np.round(xy, 3).tolist()})
                self.premise["rebinds"] += 1
                tr.rebind(xy)
                self.counter.reset()
                ev.append(f"premise: the bound cube is still, a blob at {np.round(xy, 3).tolist()} moves: rebound "
                          "(visits recounted from here)")
                return

    def _refine_target(self, o, ev):
        """Re-measure the target disk centre from depth once the cube is away from it (the reset frame may show
        the cube on or next to the disk): pixels 8-26 mm above the table within 6 cm of the bound centre."""
        self._target_refined = True
        try:
            w = backproject(o.depth, o.extrinsic)
            z = w[..., 2]
            m = np.isfinite(z) & (z > 0.008) & (z < self.scene["target_top"] + 0.008)
            m &= np.linalg.norm(w[..., :2] - self.target, axis=-1) < 0.06
            if int(m.sum()) < 15:
                return
            c = np.nanmean(w[m][:, :2], axis=0)
            shift = float(np.linalg.norm(c - self.target))
            if shift < (0.05 if self.scene.get("target_hidden") else 0.03):
                ev.append(f"target centre re-measured at step {o.step}: shift {shift * 1000:.1f} mm")
                self.target_reset = self.target.copy()
                self.target = c
                self.counter.target = c
            else:
                self.premise["breaks"].append({"step": int(o.step), "kind": "target re-measure disagrees",
                                               "shift": round(shift, 4)})
        except Exception as exc:
            self.premise["breaks"].append({"step": int(o.step), "kind": f"target re-measure failed {exc!r}"})

    # ------------------------------------------------------------------ per step
    def update(self, o) -> list:
        ev = list(self.events_pending)
        self.events_pending = []
        now = int(o.step)
        xy = None
        if self.name != "done":
            xy = self.tracker.observe(o)
            if xy is not None:
                self._count(now, np.asarray(xy, dtype=float), ev)
            self._cube_premise(o, ev)
        if not self._target_refined and xy is not None and now >= 1 and \
                np.linalg.norm(np.asarray(xy) - self.target) > 0.09:
            self._refine_target(o, ev)
        # press detection (proprioception)
        near = np.linalg.norm(o.p[:2] - self.button[:2]) < 0.035
        if self.press is None and near and o.p[2] < self.press_z:
            self.press = {"step": now, "z": round(float(o.p[2]), 4), "visits": len(self.visits),
                          "by": "field" if self.name == "push" else "other"}
            ev.append(f"press registered at step {now} (TCP z {o.p[2]:.3f}) after {len(self.visits)} counted visits")
            self._go("done")
        c = len(self.visits)
        self.t_k_est = self.predict_k(now)
        short = mem = None
        if xy is not None and c == self.k - 1:
            short = self.tracker.fit_closest(self.target, now)
            mem = self.tracker.predict_memory(self.target, self.visits, now)
            if mem is not None and short is not None and abs(mem[0] - short[0]) > 2.0 and short[0] - now < 3.0:
                mem = None                  # close to the target the local fit wins over a mismatched memory
        if mem is not None:
            # median of this and the last two path-memory predictions (each from its own match)
            self._mem_hist = [h for h in getattr(self, "_mem_hist", []) if now - h[0] <= 2] + [(now, mem[0])]
            mem = (float(np.median([h[1] for h in self._mem_hist])), mem[1], mem[2])
        pred = mem if mem is not None else short
        if self.trace is not None:
            self.trace({"step": now, "stage": self.name, "cube": None if xy is None else np.round(xy, 4).tolist(),
                        "d": None if xy is None else round(float(np.linalg.norm(xy - self.target)), 4),
                        "visits": c, "t_k_est": self.t_k_est, "short": short, "mem": mem, "p": np.round(o.p, 4).tolist()})
        if self.name == "prepare" and np.linalg.norm(o.p - self.hover) < 0.015:
            ev.append(f"over the button at step {now}: remain static")
            self._go("wait")
        if self.name in ("prepare", "wait"):
            # ready right after visit k-1 (the lap-to-lap changes make a far-horizon estimate uncertain by up to a
            # fifth of an interval), or earlier when the estimated k-th visit is closer than pre_lead steps
            go = c == self.k - 1 or self.k == 1
            if self.t_k_est is not None and self.t_k_est - now <= self.pre_lead:
                go = True
            if go and c < self.k:
                ev.append(f"ready at step {now}: down to the pre-contact pose (visits {c}/{self.k}, "
                          f"k-th visit estimated at {self.t_k_est})")
                self._go("ready")
        if self.name in ("prepare", "wait", "ready") and c == self.k - 1 and pred is not None:
            t_star, dmin, v = pred
            lead = min(max(self.aim_cm * 0.01 / max(v, 1e-3), 0.0), 2.0) if dmin < self.visit_r + 0.01 else 0.0
            t_aim = t_star - lead
            self.pred_log.append((now, round(t_star, 2), round(dmin, 4), round(v, 4), "mem" if mem is not None else "fit"))
            # push latency from here: the push registers `lat` steps after it starts at the pre-contact pose; from
            # higher up or off the button the extra way down (1.2 cm/step) and across (2 cm/step) adds to it
            extra = max(0.0, (float(o.p[2]) - self.pre[2]) / self.push_step) + \
                float(np.linalg.norm(o.p[:2] - self.pre[:2])) / 0.02
            # a local fit (no earlier pass to compare with) must also put the approach inside the visit radius
            close = dmin < (self.visit_r + 0.015 if mem is not None else self.visit_r)
            if close and mem is not None and xy is not None:
                # reach check on a path-memory prediction: from its speed now, accelerating at most to its speed at
                # the visit, the cube must be able to cover the straight distance to the target in time (a
                # mis-scaled memory at a turn-around, where the cube is almost still, predicts it far too early)
                d_now = float(np.linalg.norm(np.asarray(xy) - self.target))
                reach = max(t_star - now, 0.0) * 0.5 * (self.tracker.speed() + v) * 1.3 + self.visit_r
                if d_now > reach:
                    close = False
            if close and t_aim - now <= self.lat + extra + 0.5:
                self.pushes.append({"step": now, "t_star": round(t_star, 2), "t_aim": round(t_aim, 2),
                                    "how": "memory" if mem is not None else "fit",
                                    "dmin": round(dmin, 4), "v": round(v, 4), "z": round(float(o.p[2]), 4),
                                    "at_pre": bool(np.linalg.norm(o.p - self.pre) < 0.01)})
                ev.append(f"push at step {now}: closest approach predicted at {t_star:.1f} ({dmin:.3f} m, "
                          f"{v * 100:.1f} cm/step), aim {t_aim:.1f}, TCP z {o.p[2]:.3f}")
                self._go("push")
        if self.name == "ready" and c >= self.k:
            # the requested visit was counted before the push could start: press now (the cube may still be in
            # the target radius; it can only be later otherwise)
            self.pushes.append({"step": now, "late": True})
            ev.append(f"late push at step {now}: visit {c} already counted")
            self._go("push")
        return ev

    # ------------------------------------------------------------------ motions
    def _hold(self, o, n=1):
        return {"name": "remain static", "points": [self._stage.goal.copy()] * n, "grippers": [-1.0] * n}

    def forced_plan(self, o):
        if self.name in ("prepare", "wait", "ready", "done"):
            goal = self._stage.goal
            dist = float(np.linalg.norm(o.p - goal))
            if dist < 0.004:
                return self._hold(o)
            # the whole straight path to the stage goal at once (the joint targets run ahead of the arm, so the arm
            # moves at the planned speed; re-planning from the measured pose every few steps halves the speed)
            step = self.approach_step if self.name == "prepare" else 0.012
            n = max(int(math.ceil(dist / step)), 1)
            pts, _ = correction_path(self._stage, o.p, n, max_step=step, budget=dist + step)
            pts = list(pts) + [goal.copy()] * 2
            return {"name": f"field moves to the {self.name} pose", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "push":
            if getattr(self, "_pushed", False):
                b = self.button
                return {"name": "push the button (hold)", "points": [np.array([b[0], b[1], self.push_z])],
                        "grippers": [-1.0]}
            self._pushed = True
            b = self.button
            start = o.p.copy()
            pts = []
            if np.linalg.norm(start[:2] - b[:2]) > 0.01:
                top = np.array([b[0], b[1], max(start[2], self.pre[2])])
                pts += _line(start, top, 0.02)
                start = pts[-1]
            pts += _line(start, [b[0], b[1], self.push_z], self.push_step)
            pts += [pts[-1]] * 4
            return {"name": "push the button", "points": pts, "grippers": [-1.0] * len(pts)}
        return None

    def ledger(self) -> dict:
        return {"stage": self.name, "visit": self.k, "visits": self.visits, "intervals": [round(x, 2) for x in self.intervals()],
                "near_misses": self.near_misses, "pushes": self.pushes, "press": self.press,
                "presses": [self.press] if self.press else [], "t_k_est": self.t_k_est,
                "tracker": {"n": len(self.tracker.obs), "misses": self.tracker.misses, "max_gap": self.tracker.max_gap},
                "premise": self.premise, "checks": self.checks, "ids": self.scene["ids"],
                "target": np.round(self.target, 4).tolist(), "button": np.round(self.button, 4).tolist(),
                "pred_tail": self.pred_log[-8:]}
