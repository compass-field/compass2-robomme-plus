"""Task field for RoboMME-Plus BinFill (COMPASS2): put N cubes of each named colour into the bin, then press the button,
with cubes that ride a moving board.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read):
  - 4-6 requested cubes of 2-3 colours ("put three red cubes and three blue cubes into the bin, then press the button
    to stop"; original 1-5);
  - easy: the original static table (cubes appear during the episode), dim light;
  - medium / hard: a grey slatted board in front of the robot carries ~15 cubes at one constant velocity (+y, 2.4 /
    3.2 mm/step); cubes of many distractor colours arrive at its upstream end and leave at the other; the requested
    colours come by every ~100-150 steps; the bin (a raised frame, rim top ~0.036 m) and the button stand off the board
    at the back. The oracle grasps a cube while moving with it (TCP z 0.035) and drops it into the bin from TCP z
    0.17-0.20.

Compiled before control (plus_run_bf.py): the counts from the instruction (a model call only if the wording is not
understood); the bin, the button and the board from the reset frame (parse_scene, no model call).

Stages (field state z = (k, m)); the policy acts only in the pick stage:
  watch    hold at the start pose until a cube of a still-needed colour is tracked with enough time left on the board
  pick     target potential APPROACH above the TRACKED target; W_k a cylinder in which the policy grasps and lifts.
           Moving frame: while the board moves, every executed chunk (policy chunk, correction or ladder primitive) is
           carried along with the board (action k of a chunk is shifted by v * k through IK), so in the board's frame
           the target stands still, as the policy knows it from the original task. Gripper term: the gripper may close
           only with the TCP low over the target and no other cube as near. Retry ladder as in VideoRepick Plus
           (re-handoff at the grasp pose, then the field closes and lifts, both in the moving frame). A hold that is
           not rising is lifted by the field. At the lift the carried colour is read from the wrist and front images.
  place    field primitive, as in the demonstrations: carry high over the bin centre (refined from the wrist camera's
           view of the bin hole), open at TCP z ~0.17, rise; the drop is recorded as pending
  discard  field primitive: a lifted cube of a colour that is not needed any more is put back where it was grasped
  press    field primitive with an empty policy workspace: closed gripper over the button, slow descent until the
           episode ends (repeated a little off-centre if it does not); only once every count is met and confirmed
Stage ledger m: requested counts, confirmed and pending drops per colour, grasps (who closed), discards, premise breaks.
Premises checked every step without model calls: the target is seen (else another target, or a look from the watch
pose), the target has time left on the board, the carried colour is still needed, a drop is confirmed by vision (no cube
of that colour left on or beside the bin, none fallen back on the board near the release), the bin hole is under the
gripper before the release.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from field import Bump, Stage, Workspace
from perception import K_DEFAULT, backproject, detect_regions
from tasks.common import FIELD_CONTACT
from tasks.plus_conveyor import NAMES, ConveyorTracker, cube_blobs

APPROACH = 0.05             # hand-over height above the cube top
CUBE_HALF = 0.02
BUMP_MARGIN = 0.012
GRASP_BELOW_TOP = 0.022     # TCP height of a grasp below the cube top (demonstrations: 0.035 on the board, 0.019-0.021
                            # on the table, cube tops 0.057 / 0.042)
CLOSE_XY = 0.025
CLOSE_ABOVE_TOP = 0.0       # the TCP must be at or below the cube top when the gripper closes (grasps: ~2 cm below;
                            # closures above it end empty: original-RoboMME pool runs)
CLOSE_SEP = 0.012
HOLD_MIN, HOLD_MAX = 0.006, 0.034
OPEN_MIN = 0.036
LIFT_RISE = 0.045
LIFT_WAIT = 30
HOVER_MAX = 80
HOLE_MAX = 0.012            # m; the wrist-camera hole refines the bin estimate only within this distance
BASE_XY = (-0.615, 0.0)      # robot base (RoboMME Panda)
REACH = 0.845               # m from the base in xy: cubes farther out are not chosen (the TCP stalls at ~0.82 low over
                            # the table: original-RoboMME pool run, a cube pushed to 0.86)
NO_REACH_XY = 0.025         # a field grasp that stops this far from its target in xy twice marks the target out of reach
REPLAN = 0.015
FAST = 0.02
CARRY_Z = 0.17              # TCP height of the release over the bin (demonstrations 0.17-0.20)
RELEASE_STEPS = 6
VERIFY_DELAY = 12           # steps after a release before the drop is checked
VERIFY_R = 0.09             # m; a cube of the dropped colour this close to the bin centre after the drop, where none
                            # was seen at the lift or the release, means the drop failed (a counted cube vanishes from
                            # the scene: demonstrations, original RoboMME; board cubes pass >= 0.10 m from the bin)
LOOK_UNSEEN = 30
OCCLUDED_UNSEEN = 50        # steps; the most a target under the gripper may stay unseen
CLOSE_UNSEEN = 20           # steps; the gripper closes only over a target seen this recently
STALL_STEPS = 40
PRESS_FLOOR = 0.030
PRESS_SLOW = 0.005
GRASP_STEPS = 70            # steps a pick needs once the gripper is over the target (time-left check)
SPEED_PICK = 0.015          # m/step the arm covers on its way to a target (intercept estimate)
TIME_MARGIN = 25
UNSEEN_PICK = 40            # a candidate must have been seen within this many steps
V_READY = 5                 # velocity updates before the first pick (the board's motion is measured, not assumed)
LEAD = 3                    # steps; the arm's lag behind a moving joint target (PD controller; original-RoboMME
                            # conveyor runs: 1 cm over 16 steps at 3 mm/step): moving-frame shifts lead by this much
POLICY_HORIZON = 8          # actions of a policy chunk executed while the board moves (re-query more often)
ALIGN_XY = 0.010            # m; the field aligns the TCP over the moving target this well before the hand-over
ALIGN_Z = 0.015
PROMPT = "put one {c} cube into the bin, then press the button to stop"
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "a": 1, "an": 1}
COLOURS = ("red", "green", "blue", "yellow", "orange", "cyan", "magenta", "purple", "pink")
SYN = {"purple": "magenta", "pink": "magenta", "violet": "magenta"}


def line(a, b, step=0.012):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def parse_counts(instruction: str):
    """Requested count per colour from the instruction, or None if the wording is not understood."""
    import re
    s = instruction.lower()
    head = s.split("then")[0]
    out = {}
    for word, colour in re.findall(r"\b(\w+) (" + "|".join(COLOURS) + r") cubes?\b", head):
        n = WORDS.get(word, int(word) if word.isdigit() else None)
        if n is None:
            return None
        c = SYN.get(colour, colour)
        out[c] = out.get(c, 0) + n
    if not out or "into the bin" not in s:
        return None
    # every colour word of the request must have been read with a count
    named = set(SYN.get(c, c) for c in re.findall(r"\b(" + "|".join(COLOURS) + r")\b", head))
    if named != set(out):
        return None
    return out


# ---------------------------------------------------------------------------------------------------------- scene
def _rim_centre(world, z, centre, top, r=0.09):
    """Centre of a bin rim: mid-range of the rim-top pixels near `centre` (robot-base pixels excluded)."""
    with np.errstate(invalid="ignore"):
        m = np.isfinite(z) & (np.abs(z - top) < 0.008) & (world[..., 0] > -0.47) & \
            (np.linalg.norm(np.nan_to_num(world[..., :2], nan=9.0) - np.asarray(centre)[:2], axis=-1) < r)
    if m.sum() < 20:
        return np.asarray(centre, float)[:2], int(m.sum())
    p = world[m][:, :2]
    return (np.percentile(p, 2, axis=0) + np.percentile(p, 98, axis=0)) / 2, int(m.sum())


def parse_scene(o):
    """Bin, button and board from the reset frame's front RGB-D image (no model call).

    Returns:
        dict: bin (xy), bin_top, bin_from, button (xy or None), button_top, board (((x0, x1), (y0, y1)) or None),
        board_top, exclude (detector exclusion discs), regions (the region table).
    """
    regs = detect_regions(o.rgb, np.asarray(o.depth), np.asarray(o.extrinsic, dtype=float))
    world = backproject(o.depth, np.asarray(o.extrinsic, dtype=float), K_DEFAULT)
    z = world[..., 2]
    board = None
    board_top = None
    big = [r for r in regs if r.kind == "raised" and r.half_extent[0] > 0.08 and r.half_extent[1] > 0.12
           and r.top_z < 0.03 and r.colour in ("grey", "white", "black")]
    if big:
        b = max(big, key=lambda r: r.n_pixels)
        c, h = b.centre, b.half_extent
        board = ((round(c[0] - h[0], 3), round(c[0] + h[0], 3)), (round(c[1] - h[1], 3), round(c[1] + h[1], 3)))
        board_top = float(b.top_z)
    # button: a small grey/white raised block ~3.4 cm high
    btn = [r for r in regs if r.kind == "raised" and r.colour in ("grey", "white") and max(r.half_extent[:2]) < 0.035
           and 0.02 < r.top_z < 0.06]
    button = np.array(btn[0].centre[:2]) if btn else None
    button_top = float(btn[0].top_z) if btn else None
    if len(btn) > 1:
        b = max(btn, key=lambda r: r.n_pixels)
        button, button_top = np.array(b.centre[:2]), float(b.top_z)
    # bin: the light-brown rim (hue ~20-40, raised 3.5-5.5 cm) with the dark hole inside
    rims = [r for r in regs if r.kind == "raised" and r.colour in ("orange", "yellow", "red", "white") and
            0.025 < r.top_z < 0.07 and max(r.half_extent[:2]) > 0.03]
    holes = [r for r in regs if r.colour == "black" and r.top_z < 0.04]
    bin_xy, bin_top, src = None, 0.05, "none"
    if rims:
        rim = max(rims, key=lambda r: r.n_pixels)
        bin_top = float(rim.top_z)
        bin_xy, npx = _rim_centre(world, z, rim.centre, rim.top_z)
        src = f"rim region {rim.id} ({npx} px)"
        near = [h for h in holes if np.linalg.norm(np.array(h.centre[:2]) - bin_xy) < 0.06]
        if near:
            src += f", hole region {near[0].id}"
    elif holes:
        h = max(holes, key=lambda r: r.n_pixels)
        bin_xy, src = np.array(h.centre[:2]), f"hole region {h.id}"
    exclude = []
    if bin_xy is not None:
        exclude.append((bin_xy, 0.085))
    if button is not None:
        exclude.append((button, 0.04))
    return {"bin": bin_xy, "bin_top": bin_top, "bin_from": src, "button": button, "button_top": button_top,
            "board": board, "board_top": board_top, "exclude": exclude, "regions": regs}


def wrist_hole(o, guess, top, r=0.08):
    """Bin hole centre seen by the wrist camera from above (dark pixels below the rim top near `guess`), or None."""
    if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
        return None
    K = getattr(o, "wrist_K", None)
    w = backproject(o.wrist_depth, np.asarray(o.wrist_extrinsic, float), K_DEFAULT if K is None else np.asarray(K, float))
    hsv = np.asarray(Image.fromarray(np.asarray(o.wrist, dtype=np.uint8)).convert("HSV")).astype(float)
    val = hsv[..., 2] / 255.0
    with np.errstate(invalid="ignore"):
        m = np.isfinite(w[..., 2]) & (w[..., 2] < top - 0.01) & (val < 0.18) & \
            (np.linalg.norm(np.nan_to_num(w[..., :2], nan=9.0) - np.asarray(guess)[:2], axis=-1) < r)
    if m.sum() < 60:
        return None
    p = w[m][:, :2]
    c = (np.percentile(p, 3, axis=0) + np.percentile(p, 97, axis=0)) / 2
    return c if np.linalg.norm(c - np.asarray(guess)[:2]) < 0.04 else None


def carried_colour(o, min_px=10):
    """Colour of the cube held by the gripper: saturated pixels within 4 cm of the TCP in the wrist and front RGB-D
    images vote by colour class. Returns (colour or None, votes)."""
    from tasks.plus_conveyor import CLASSES, _class_map
    votes = {}
    cams = [(getattr(o, "rgb", None), o.depth, o.extrinsic, None)]
    if getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
        cams.append((o.wrist, o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None)))
    for rgb, dep, E, K in cams:
        if rgb is None or dep is None or E is None:
            continue
        w = backproject(dep, np.asarray(E, float), K_DEFAULT if K is None else np.asarray(K, float))
        near = np.linalg.norm(np.nan_to_num(w, nan=9.0) - np.asarray(o.p)[None, None], axis=-1) < 0.04
        if not near.any():
            continue
        hsv = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("HSV")).astype(float)
        sat, val = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
        cls = _class_map(hsv[..., 0] * 360.0 / 255.0)
        ok = near & (sat > 0.4) & (val > 0.12)
        for i, (name, _) in enumerate(CLASSES):
            votes[name] = votes.get(name, 0) + int(np.sum(ok & (cls == i)))
    if not votes:
        return None, votes
    best = max(votes, key=votes.get)
    return (best if votes[best] >= min_px else None), votes


# ---------------------------------------------------------------------------------------------------------- field
class BinFillPlusField:
    """Task field of RoboMME-Plus BinFill (see the module docstring).

    Args:
        counts: Requested cubes per colour.
        instruction: The task instruction.
        scene: parse_scene() of the reset frame.
        home: TCP position at the start of control (the watch pose).
        step_limit: Control step limit of the episode.
        log, trace: Optional callables (event lines, per-step dicts).
        prompt: "colour" (stage prompt naming the target's colour, default) or "task" (the instruction).
        moving_frame: Carry executed chunks along with the board (default True).
        verify: Confirm drops by vision before they count (default True).
        board: Board extent [[x0, x1], [y0, y1]] replacing the one read from the reset frame (offline harness only).
    """

    def __init__(self, counts, instruction, scene, home, step_limit=None, log=None, trace=None, prompt="colour",
                 moving_frame=True, verify=True, board=None):
        self.counts = {c: int(n) for c, n in counts.items() if int(n) > 0}
        self.instruction = instruction
        self.scene = scene
        self.bin = np.asarray(scene["bin"], float) if scene["bin"] is not None else None
        self.bin_top = float(scene["bin_top"] or 0.05)
        self.button = None if scene["button"] is None else np.asarray(scene["button"], float)
        self.home = np.asarray(home, dtype=float).copy()
        self.step_limit = step_limit or 1300
        self.log = log or (lambda m: None)
        self.trace = trace
        self.prompt_mode = prompt
        self.moving_frame = moving_frame
        self.verify_on = verify
        if board is not None:              # offline harness only (tools/binfill/fake_plus_bf.py): the band of its conveyor
            scene["board"] = tuple(tuple(float(a) for a in r) for r in board)
        self.tracker = ConveyorTracker(exclude=scene["exclude"], board=scene["board"], log=self.log)
        # ledger
        self.confirmed = {c: 0 for c in self.counts}
        self.pending = []               # drops waiting for the vision check: {colour, step, xy, before}
        self.drops = []
        self.grasps = []
        self.discards = 0
        self.premise = {"looks": 0, "breaks": [], "blocked_closures": 0, "retargets": 0, "bin_refined": 0}
        # state
        self.name = "watch"
        self.target = None
        self.held = False
        self.hold = self.hover = self.carry = 0
        self.level = self.exits = 0
        self.was_inside = False
        self.closed_seen = False
        self.empty_closures = 0
        self.grasp_z = self.grasp_xy = None
        self.max_rise = 0.0
        self._field_grasp = None
        self._changed = False
        self._goal_xy = None
        self._tcp_hist = []
        self.stalls = 0
        self.carry_colour = None
        self._pd = None
        self._press = None
        self.press_tries = 0
        self.events_pending = []
        self.ep = None
        self._home_quat = None
        self.look_since = None
        self.aligned = False
        self._known_bin = []          # cubes of the carried colour near the bin, seen at the lift
        self.no_reach = []            # xy of static targets a field grasp could not reach
        self._no_reach_n = {}
        self._stage = self._build()

    # ------------------------------------------------------------------ ledger helpers
    def remaining(self, colour):
        pend = sum(1 for p in self.pending if p["colour"] == colour)
        return self.counts.get(colour, 0) - self.confirmed.get(colour, 0) - pend

    def needed(self):
        return [c for c in self.counts if self.remaining(c) > 0]

    def done(self):
        return all(self.confirmed[c] >= self.counts[c] for c in self.counts) and not self.pending

    def steps_left(self, o) -> int:
        return int(self.step_limit) - int(o.step)

    def prompt(self):
        if self.prompt_mode == "task" or self.target is None:
            return self.instruction
        return PROMPT.format(c=self.tracker.by_key[self.target].colour)

    # ------------------------------------------------------------------ field construction
    def _cube_bumps(self, skip=None):
        out = []
        for t in self.tracker.live():
            if t.key == skip or t.held:
                continue
            p = self.tracker.pos(t.key)
            h = CUBE_HALF + BUMP_MARGIN
            out.append(Bump(f"{t.colour}{t.key}", np.array([p[0], p[1], t.top / 2]), np.array([h, h, t.top / 2 + 0.035])))
        return out

    def _scene_bumps(self):
        out = []
        if self.button is not None:
            out.append(Bump("button", np.array([self.button[0], self.button[1], 0.02]), np.array([0.05, 0.05, 0.06])))
        if self.bin is not None:
            out.append(Bump("bin", np.array([self.bin[0], self.bin[1], self.bin_top / 2]),
                            np.array([0.075, 0.075, self.bin_top / 2 + 0.04])))
        return out

    def _build(self) -> Stage:
        if self.name == "pick" and self.target is not None:
            t = self.tracker.by_key[self.target]
            p = self.tracker.pos(self.target)
            goal = np.array([p[0], p[1], t.top + APPROACH])
            self._goal_xy = goal[:2].copy()
            near = [b for b in self._cube_bumps(skip=self.target) if np.linalg.norm(b.centre[:2] - p) < 0.2]
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, 0.05, 0.30, guard=0.5), near + self._scene_bumps(),
                         prompt=self.prompt(), gripper=1.0, transit_z=0.20)
        goal = self.home.copy()
        return Stage(self.name, goal, [0.06] * 3, Workspace(goal, 0.05, 0.6), [], prompt=self.prompt(), gripper=1.0)

    def _go(self, name):
        self.name, self._changed = name, True
        self.hover = self.carry = 0
        self.level = self.exits = 0
        self.was_inside = self.closed_seen = False
        self._field_grasp = None
        self._tcp_hist = []
        if name == "pick":
            self.max_rise = 0.0
            self.aligned = False
        if name == "look":
            self.look_since = None
        self._stage = self._build()

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def ledger(self) -> dict:
        return {"stage": self._stage.name, "counts": self.counts, "confirmed": self.confirmed,
                "remaining": {c: self.remaining(c) for c in self.counts}, "pending": len(self.pending),
                "placed": self.drops, "grasps": self.grasps, "discards": self.discards, "premise": self.premise,
                "empty_closures": self.empty_closures, "press_tries": self.press_tries, "tracker": self.tracker.summary(),
                "bin": None if self.bin is None else np.round(self.bin, 3).tolist()}

    def _trace(self, o, extra=None):
        if self.trace is None:
            return
        d = {"step": o.step, "stage": self.name, "tcp": np.round(o.p, 3).tolist(), "finger": round(float(o.finger), 4),
             "v": np.round(self.tracker.v * 1000, 2).tolist(), "target": None if self.target is None else str(self.target)}
        if self.target is not None and self.target in self.tracker.by_key:
            d["tpos"] = np.round(self.tracker.pos(self.target), 3).tolist()
            d["tmiss"] = self.tracker.unseen(self.target)
        if o.step % 10 == 0:
            d["tracks"] = self.tracker.snapshot()
        d.update(extra or {})
        self.trace(d)

    # ------------------------------------------------------------------ target choice
    def _choose(self, o):
        """Tracked cube of a needed colour with enough time left on the board, nearest to intercept; None if none."""
        need = self.needed()
        if not need or self.tracker.v_n < V_READY:
            return None
        best, bs = None, None
        for t in self.tracker.live():
            if t.colour not in need or t.held or self.tracker.unseen(t.key) > UNSEEN_PICK:
                continue
            p = self.tracker.pos(t.key)
            if p[0] < -0.33 or p[0] > 0.22 or abs(p[1]) > 0.36:
                continue
            if np.hypot(p[0] - BASE_XY[0], p[1] - BASE_XY[1]) > REACH:
                continue
            if any(np.linalg.norm(p - q) < 0.04 for q in self.no_reach) and not self.tracker.moving():
                continue
            travel = np.linalg.norm(np.array([p[0], p[1], t.top + APPROACH]) - o.p) / SPEED_PICK
            if self.tracker.time_left(t.key, margin=0.03) < travel + GRASP_STEPS + TIME_MARGIN:
                continue
            s = travel
            for u in self.tracker.live():
                if u.key == t.key or u.held:
                    continue
                d = float(np.linalg.norm(self.tracker.pos(u.key) - p))
                if d < 0.06:
                    s += 40.0 * (0.06 - d) / 0.06 + 10.0
            if bs is None or s < bs:
                best, bs = t.key, s
        return best

    def _start_pick(self, o, ev, why=""):
        k = self._choose(o)
        if k is None:
            if self.name != "watch":
                self._go("watch")
            return False
        self.target = k
        t = self.tracker.by_key[k]
        ev.append(f"target {k} ({t.colour}) at {np.round(self.tracker.pos(k), 3).tolist()} top {t.top:.3f}, time left "
                  f"{self.tracker.time_left(k):.0f} steps, board v {np.round(self.tracker.v * 1000, 2).tolist()} mm/step"
                  f"{' (' + why + ')' if why else ''}; needed {[(c, self.remaining(c)) for c in self.needed()]}")
        self._go("pick")
        return True

    # ------------------------------------------------------------------ hooks
    def on_decision(self, dec):
        if self.name != "pick" or self.hold > 0:
            return
        left = dec["reason"] == "leaves workspace" or (
            dec["reason"] == "potential increases" and self.was_inside and not dec["inside_workspace"])
        if not dec["accept"] and left:
            self.exits += 1
            self.aligned = False
        self.was_inside = bool(dec["inside_workspace"]) or (self.was_inside and not dec["accept"])

    def before_query(self, o) -> list:
        if self.name == "pick" and self.hold == 0:
            self._stage = self._build()           # the board frame at the query: the target where it is now
        return []

    def _close_ok(self, o) -> bool:
        """The cube nearest the TCP is of a needed colour, within CLOSE_XY, the TCP low over it, no other cube about
        as near. It becomes the target if it is not (same-coloured cubes are interchangeable)."""
        live = [u for u in self.tracker.live() if not u.held]
        if not live:
            return False
        ds = sorted((float(np.linalg.norm(o.p[:2] - self.tracker.pos(u.key))), u.key) for u in live)
        d, k = ds[0]
        u = self.tracker.by_key[k]
        if d > CLOSE_XY or o.p[2] > u.top + CLOSE_ABOVE_TOP or u.colour not in self.needed():
            return False
        if self.tracker.unseen(k) > CLOSE_UNSEEN:
            return False
        if len(ds) > 1 and ds[1][0] <= d + CLOSE_SEP:
            return False
        if k != self.target:
            self.events_pending.append(f"the gripper closes over cube {k} ({u.colour}), not target {self.target}: "
                                       f"it becomes the target")
            self.target = k
        return True

    def gripper(self, o, cmd):
        """Gripper term: in the pick stage the gripper closes only over the target, and a held cube stays held
        until it is lifted (the policy re-opens on a moving board: original-RoboMME conveyor runs)."""
        if self.name == "pick" and self.held and cmd > 0:
            self.premise["kept_closed"] = self.premise.get("kept_closed", 0) + 1
            return -1.0
        if self.name == "pick" and cmd < 0 and self.hold == 0 and self._field_grasp is None and o.cmd_gripper > 0:
            if self.target is None or not self._close_ok(o):
                self.premise["blocked_closures"] += 1
                return 1.0
        return cmd

    def _shift_active(self):
        if not (self.moving_frame and self.tracker.moving()):
            return False
        if self.name != "pick":
            return False
        if self.held and self.grasp_z is not None and self._last_z is not None and self._last_z > self.grasp_z + 0.02:
            return False
        return True

    def transform_chunk(self, ep, o, chunk):
        """Moving frame: carry the executed chunk along with the board (action k shifted by v * k through IK)."""
        if not self._shift_active():
            return chunk
        v = np.array([self.tracker.v[0], self.tracker.v[1], 0.0])
        out = []
        seed = o.q
        chunk = np.asarray(chunk, dtype=float)[:POLICY_HORIZON]
        for k, a in enumerate(chunk, start=1):
            p, quat = ep.kin.fk_pose(a[:7])
            p = p + ep.kin.offset + v * (k + LEAD)
            sol = ep.kin.ik(p, quat, seed)
            if sol is None:
                sol = a[:7]
            seed = sol
            out.append(np.concatenate([sol, [a[7]]]))
        return np.array(out)

    def _mv(self, pts):
        """Points of a field primitive in the moving frame (shifted along with the board)."""
        if not self._shift_active():
            return pts
        v = np.array([self.tracker.v[0], self.tracker.v[1], 0.0])
        return [np.asarray(p, float) + v * (k + LEAD) for k, p in enumerate(pts, start=1)]

    def _orient(self):
        ep = self.ep
        if ep is None:
            return
        if self._home_quat is None:
            self._home_quat = ep.home_quat.copy()
        ep.home_quat, ep.restore_orientation = self._home_quat, self.name != "pick"

    def _holding(self, o) -> bool:
        """Closed command, fingers between HOLD_MIN and HOLD_MAX and no longer closing (a closing gripper passes
        through the band before it stops on a cube or on nothing)."""
        prev = getattr(self, "_prev_finger", None)
        self._prev_finger = float(o.finger)
        return o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX and prev is not None and abs(o.finger - prev) < 0.0015

    # ------------------------------------------------------------------ update
    _last_z = None

    def update(self, o) -> list:
        ev, self.events_pending = self.events_pending, []
        self._last_z = float(o.p[2])
        n0 = len(self.tracker.events)
        self.tracker.observe(o, tcp=o.p, held_key=self.target if self.held else None)
        ev += self.tracker.events[n0:]
        self._verify(o, ev)
        if self.name == "watch":
            if self.done():
                ev.append(f"every count met and confirmed {self.confirmed}: press")
                self._go("press")
            elif self.needed():
                self._start_pick(o, ev)
        elif self.name == "look":
            if self.look_since is None:
                self.look_since = o.step
            if o.step - self.look_since >= 8:
                self._go("watch")
        elif self.name == "pick":
            ev += self._update_pick(o)
        elif self.name in ("place", "discard"):
            ev += self._update_release(o)
        self._trace(o)
        self._orient()
        return ev

    def _verify(self, o, ev):
        """Confirm pending drops by vision: no cube of the dropped colour on or beside the bin, none fallen back."""
        for p in list(self.pending):
            if o.step < p["step"] + VERIFY_DELAY:
                continue
            self.pending.remove(p)
            now = self._bin_cubes(o, p["colour"])
            n = len(now)
            # a cube of the dropped colour near the bin where none was seen before the drop (at the lift, when the
            # arm is away from the bin, or at the release) is the dropped one: the drop failed
            new = [q for q in now if all(np.linalg.norm(q - k) > 0.03 for k in np.asarray(p.get("known", []), float).reshape(-1, 2))]
            ok = (not new) or not self.verify_on
            p["confirmed"] = bool(ok)
            p["seen_after"] = n
            p.pop("known", None)
            if ok:
                self.confirmed[p["colour"]] += 1
                ev.append(f"drop of a {p['colour']} cube confirmed (step {p['step']}): confirmed {self.confirmed}")
            else:
                self.premise["breaks"].append({"step": o.step, "kind": "drop not confirmed", "colour": p["colour"]})
                ev.append(f"premise: a {p['colour']} cube is still seen at the bin or the release ({p['before']} -> {n}): "
                          f"not counted; remaining {self.remaining(p['colour'])}")
                if self.name == "press" and self._press is None:
                    self._go("watch")

    def _near_bin(self, o, colour, xy=None):
        """Number of cubes of `colour` seen near the bin (see _bin_cubes)."""
        return len(self._bin_cubes(o, colour))

    def _bin_cubes(self, o, colour):
        """Positions of cubes of `colour` seen within VERIFY_R of the bin centre, table to 12 cm (front and wrist)."""
        dets = []
        cams = [(o.rgb, o.depth, o.extrinsic, None, "front")]
        if getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
            cams.append((o.wrist, o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None), "wrist"))
        import tasks.plus_conveyor as pc
        band = pc.TOP_BAND
        pc.TOP_BAND = (0.025, 0.12)
        try:
            for rgb, dep, E, K, cam in cams:
                dets += [d for d in cube_blobs(rgb, dep, E, K, cam=cam) if d["colour"] == colour]
        finally:
            pc.TOP_BAND = band
        # a held cube (TCP z >= 0.17 over the bin) is above the height band
        hits = [d for d in dets if self.bin is not None and np.linalg.norm(d["xy"] - self.bin) < VERIFY_R]
        # front and wrist may both see one cube: count distinct positions
        uniq = []
        for d in hits:
            if all(np.linalg.norm(d["xy"] - u) > 0.03 for u in uniq):
                uniq.append(d["xy"])
        return uniq

    def _update_pick(self, o) -> list:
        ev = []
        k = self.target
        if k is None or k not in self.tracker.by_key or (self.tracker.by_key[k].gone and not self.held):
            self._start_pick(o, ev, "target track lost")
            return ev
        holding = self._holding(o)
        self.hold = self.hold + 1 if holding else 0
        tpos = self.tracker.pos(k)
        t = self.tracker.by_key[k]
        if self.hold == 0 and o.cmd_gripper > 0:
            if self.steps_left(o) <= 0:
                return ev
            # premise: time left on the board for this target
            tl = self.tracker.time_left(k, margin=0.02)
            if tl < 25 and self._field_grasp is None:
                self.premise["retargets"] += 1
                self.premise["breaks"].append({"step": o.step, "kind": "target leaving the board", "time_left": round(tl, 1)})
                ev.append(f"premise: target {k} leaves the board in {tl:.0f} steps: another target")
                self.target = None
                if not self._start_pick(o, ev, "previous target leaving"):
                    self._go("watch")
                return ev
            if self._goal_xy is not None and np.linalg.norm(tpos - self._goal_xy) > REPLAN and not self.tracker.moving():
                self._stage = self._build()
                if self._field_grasp is None:
                    self._changed = True
            self._tcp_hist.append(o.p - np.array([*self.tracker.v, 0.0]) * o.step)     # TCP in the board frame
            if len(self._tcp_hist) > STALL_STEPS:
                self._tcp_hist.pop(0)
            stalled = (len(self._tcp_hist) == STALL_STEPS and self._field_grasp is None
                       and np.linalg.norm(self._tcp_hist[-1] - self._tcp_hist[0]) < 0.005
                       and max(np.linalg.norm(q - self._tcp_hist[0]) for q in self._tcp_hist) < 0.008)
            if stalled and self.stalls >= 1 and self.tracker.unseen(k) == 0:
                self.stalls += 1
                self.premise["breaks"].append({"step": o.step, "kind": "stalled again: field grasp"})
                ev.append("premise: TCP stalled again in the pick stage: field grasp")
                self._tcp_hist = []
                self.level = 2 if FIELD_CONTACT else 1
                self._field_grasp = {"phase": "descend"}
                return ev
            if stalled:
                self.stalls += 1
            # the arm hides a target it is over from the front camera, and the wrist camera sees it cut by the
            # image border: unseen counts only while the TCP is away from the target
            # (at most OCCLUDED_UNSEEN steps: a track unseen that long under the gripper is a ghost: original-RoboMME
            # conveyor runs closed on empty board again and again)
            occluded = np.linalg.norm(o.p[:2] - tpos) < 0.07 and o.p[2] < t.top + 0.15
            unseen = self.tracker.unseen(k)
            if stalled or (unseen >= LOOK_UNSEEN and not occluded) or unseen >= OCCLUDED_UNSEEN:
                kind = "stalled" if stalled else "target unseen"
                self.premise["breaks"].append({"step": o.step, "kind": kind, "steps": self.tracker.unseen(k)})
                if not stalled:
                    # another visible target first; a look from the watch pose otherwise
                    alt = self._choose(o)
                    if alt is not None and alt != k:
                        self.premise["retargets"] += 1
                        ev.append(f"premise: target {k} unseen for {self.tracker.unseen(k)} steps: another target")
                        self._start_pick(o, ev, "previous target unseen")
                        return ev
                self.premise["looks"] += 1
                ev.append(f"premise: {'TCP stalled' if stalled else f'target unseen for {self.tracker.unseen(k)} steps'} "
                          f"in the pick stage: look")
                self._go("look")
                return ev
        inside = bool(self._stage.workspace.contains(o.p))
        if o.cmd_gripper > 0:
            self.closed_seen = False
        elif o.finger <= HOLD_MIN and not self.closed_seen:
            self.closed_seen = True
            self.empty_closures += 1
            self.exits += 2
            ev.append(f"empty closure at z {o.p[2]:.3f}")
        self.hover = self.hover + 1 if (inside and o.cmd_gripper > 0) else 0
        if self.hold == 3 and not self.held:
            self.grasp_z, self.grasp_xy = float(o.p[2]), o.p[:2].copy()
            d = float(np.linalg.norm(tpos - o.p[:2]))
            who = ("policy", "policy at the grasp pose", "field")[self.level] if self._field_grasp is None else "field"
            self.grasps.append({"step": o.step, "z": round(float(o.p[2]), 3), "by": who, "target": str(k),
                                "colour": t.colour, "xy_err": round(d, 3)})
            ev.append(f"holding at z {o.p[2]:.3f}: target {k} ({t.colour}) at {d:.3f} m, by {who}")
            self.held = True
            self.tracker.set_held(k, True, o.p[:2])
            for u in self.tracker.live(t.colour):
                if u.key != k and np.linalg.norm(self.tracker.pos(u.key) - o.p[:2]) < 0.03:
                    self.tracker.remove(u.key, f"duplicate of the held cube {k}")
            self.carry = 0
        if self.held and self.hold >= 3:
            rise = float(o.p[2] - self.grasp_z)
            self.max_rise = max(self.max_rise, rise)
            self.carry += 1
            if rise > LIFT_RISE:
                colour, votes = carried_colour(o)
                seen = colour is not None
                colour = colour or t.colour
                self.carry_colour = colour
                self._known_bin = self._bin_cubes(o, colour) if self.verify_on else []
                ev.append(f"cube {k} lifted (rise {rise:.3f}) at step {o.step}: carried colour {colour} "
                          f"({'seen' if seen else 'assumed'}, votes { {c: v for c, v in votes.items() if v} })")
                if colour != t.colour:
                    self.premise["breaks"].append({"step": o.step, "kind": "carried colour differs", "tracked": t.colour,
                                                   "seen": colour})
                if self.remaining(colour) > 0:
                    self._go("place")
                else:
                    self.premise["breaks"].append({"step": o.step, "kind": "carried colour not needed", "colour": colour})
                    ev.append(f"{colour} is not needed: put it back")
                    self.discards += 1
                    self._go("discard")
                self._pd = None
                return ev
        if self.hold == 0 and self.held:
            self.held = False
            self.tracker.set_held(k, False, o.p[:2])
            ev.append(f"cube {k} no longer held (finger {o.finger:.3f}) before the lift")
        return ev

    def _update_release(self, o) -> list:
        ev = []
        st = self._pd
        if st is None:
            return ev
        if self.held and o.cmd_gripper > 0 and o.finger > HOLD_MAX:
            self.held = False
            st["released"] = o.step
            k = self.target
            if self.name == "place":
                d = float(np.linalg.norm(o.p[:2] - st["bin"]))
                seen = self._bin_cubes(o, self.carry_colour) if self.verify_on else []
                known = list(self._known_bin or []) + [q for q in seen if all(np.linalg.norm(q - k) > 0.03
                                                                              for k in (self._known_bin or []))]
                before = len(known)
                rec = {"colour": self.carry_colour, "step": o.step, "xy": np.round(o.p[:2], 3).tolist(),
                       "bin_err": round(d, 3), "before": before, "confirmed": None,
                       "known": [np.round(q, 3).tolist() for q in known]}
                self.drops.append(rec)
                self.pending.append(rec)
                if k is not None and k in self.tracker.by_key:
                    self.tracker.set_held(k, False)
                    self.tracker.remove(k, "dropped into the bin")
                ev.append(f"released a {self.carry_colour} cube over the bin (xy error {d:.3f}) at step {o.step}; pending "
                          f"check; remaining {[(c, self.remaining(c)) for c in self.counts]}")
            else:
                if k is not None and k in self.tracker.by_key:
                    self.tracker.set_held(k, False, o.p[:2])
                ev.append(f"unneeded {self.carry_colour} cube put back at step {o.step}")
            self.target = None
        if not self.held and st.get("released") is not None and o.step >= st["released"] + RELEASE_STEPS:
            self.hold = 0
            self.grasp_z = None
            self._pd = None
            self.stalls = 0
            self._go("watch")
            if self.done():
                self._go("press")
            else:
                self._start_pick(o, ev)
        elif self.held and o.cmd_gripper < 0 and o.finger <= HOLD_MIN:
            ev.append(f"cube lost while carrying (finger {o.finger:.3f}): back to the board")
            self.held = False
            if self.target is not None and self.target in self.tracker.by_key:
                self.tracker.set_held(self.target, False, o.p[:2])
                self.tracker.remove(self.target, "lost while carrying")
            self.target = None
            self._pd = None
            self._go("watch")
        return ev

    # ------------------------------------------------------------------ primitives
    def _hold_plan(self, o, n=4, g=1.0):
        return {"name": "hold still", "points": [o.p.copy()] * n, "grippers": [g] * n}

    def _place_plan(self, o):
        """Carry the held cube high over the bin centre (as the demonstrations), open, stay (the drop)."""
        b = self.bin
        cz = max(CARRY_Z, self.bin_top + 0.12)
        up = np.array([o.p[0], o.p[1], max(o.p[2], cz)])
        over = np.array([b[0], b[1], cz])
        pts = line(o.p, up, FAST) + line(up, over, FAST)
        self._pd = {"bin": b.copy(), "released": None, "phase": "carry", "z": cz}
        return {"name": "carry the cube over the bin", "points": pts, "grippers": [-1.0] * len(pts)}

    def _press_plan(self, o):
        b = self.button
        off = [(0, 0), (-0.008, 0), (0.008, 0), (0, 0.008), (0, -0.008)][self.press_tries % 5]
        x, y = b[0] + off[0], b[1] + off[1]
        start = o.p.copy()
        pts = []
        if start[2] < 0.10:
            pts += line(start, [start[0], start[1], 0.11], FAST)
            start = pts[-1]
        above = np.array([x, y, 0.09])
        low = np.array([x, y, PRESS_FLOOR])
        pts += line(start, above, FAST) + line(above, low, PRESS_SLOW) + [low] * 4 + line(low, [x, y, 0.09], 0.012)
        self.press_tries += 1
        return {"name": "push the button", "points": pts, "grippers": [-1.0] * len(pts)}

    def _follow_grasp(self, o, level):
        """Ladder primitive in the moving frame: short descents re-aimed at the tracked target; level 1 hands back at
        the grasp pose, level 2 closes and lifts."""
        k = self.target
        st = self._field_grasp
        tp = self.tracker.pos(k)
        top = self.tracker.by_key[k].top
        gz = top - GRASP_BELOW_TOP
        rel = o.p - np.array([*self.tracker.v, 0.0]) * (o.step - st.get("t", o.step))
        if st.get("last_rel") is not None and np.linalg.norm(rel - st["last_rel"]) < 0.002:
            st["still"] = st.get("still", 0) + 1
        else:
            st["still"] = 0
        st["last_rel"], st["t"] = rel, o.step
        if st["still"] >= 6 and st["phase"] in ("descend", "handback"):
            self._field_grasp = None
            self.level = 0
            self.events_pending.append("field grasp: no progress: back to the policy")
            if np.linalg.norm(o.p[:2] - tp) > NO_REACH_XY:
                n = self._no_reach_n[k] = self._no_reach_n.get(k, 0) + 1
                if n >= 2:
                    # premise: the target is out of the arm's reach: another target
                    self.no_reach.append(tp.copy())
                    self.premise["breaks"].append({"step": o.step, "kind": "target out of reach",
                                                   "xy": np.round(tp, 3).tolist()})
                    self.events_pending.append(f"premise: target {k} at {np.round(tp, 3).tolist()} out of reach "
                                               f"(TCP stops {np.linalg.norm(o.p[:2] - tp):.3f} m away): another target")
                    self.tracker.remove(k, "out of reach")
            return self._hold_plan(o, 2, 1.0)
        name = "re-handoff at the grasp pose" if level == 1 else "field closes the gripper and lifts"
        if st["phase"] == "descend":
            above = np.array([tp[0], tp[1], top + APPROACH])
            grasp = np.array([tp[0], tp[1], gz])
            dxy = float(np.linalg.norm(o.p[:2] - tp))
            if dxy > 0.025 and o.p[2] < above[2] - 0.01:
                # low and off the target: rise first (moving sideways low with open fingers pushes the cube away:
                # original-RoboMME pool run)
                pts = line(o.p, np.array([o.p[0], o.p[1], above[2]]), 0.015)[:4]
            elif dxy > 0.015 and o.p[2] >= above[2] - 0.01:
                pts = line(o.p, above, 0.015)[:4]
            else:
                pts = line(o.p, grasp, 0.010)[:4]
                if np.linalg.norm(o.p - grasp) < 0.012:
                    # the field closes only over a target seen recently (else the policy decides at the grasp pose)
                    st["phase"] = "close" if level == 2 and self.tracker.unseen(k) <= CLOSE_UNSEEN else "handback"
            return {"name": name, "points": self._mv(pts), "grippers": [1.0] * len(pts)}
        if st["phase"] == "handback":
            self._field_grasp = None
            pts = [np.array([tp[0], tp[1], gz])] * 4
            return {"name": name, "points": self._mv(pts), "grippers": [1.0] * 4}
        if st["phase"] == "close":
            st["n"] = st.get("n", 0) + 1
            pts = [o.p.copy()] * 4
            if st["n"] >= 3:
                st["phase"] = "lift"
            return {"name": name, "points": self._mv(pts), "grippers": [-1.0] * 4}
        topp = o.p + [0, 0, LIFT_RISE + 0.03]
        pts = line(o.p, topp, 0.012)
        self._field_grasp = None
        return {"name": name, "points": pts, "grippers": [-1.0] * len(pts)}

    def forced_plan(self, o):
        """Field primitives of the current stage (None in a pick stage hands the step to the policy)."""
        if self.name in ("watch", "look"):
            if np.linalg.norm(o.p - self.home) > 0.01:
                pts = line(o.p, self.home, FAST)[:8]
                return {"name": "move to the watch pose", "points": pts, "grippers": [1.0] * len(pts)}
            return self._hold_plan(o, 2, 1.0)
        if self.name == "place":
            st = self._pd
            if st is None:
                return self._place_plan(o)
            over = np.array([st["bin"][0], st["bin"][1], st["z"]])
            if st.get("released") is None and st["phase"] == "carry":
                st["settle"] = st.get("settle", 0) + 1
                if not st.get("refined") and np.linalg.norm(o.p[:2] - over[:2]) < 0.02:
                    st["refined"] = True
                    hole = wrist_hole(o, st["bin"], self.bin_top)
                    # a hole seen more than HOLE_MAX off the estimate is another dark patch (original-RoboMME pool
                    # run: 2.2 cm off, the cube landed beside the bin)
                    if hole is not None and 0.004 < np.linalg.norm(hole - st["bin"]) < HOLE_MAX:
                        self.premise["bin_refined"] += 1
                        self.events_pending.append(f"bin hole seen below the gripper at {np.round(hole, 3).tolist()} "
                                                   f"(estimate {np.round(st['bin'], 3).tolist()})")
                        st["bin"] = hole
                        self.bin = 0.5 * self.bin + 0.5 * hole
                        over = np.array([hole[0], hole[1], st["z"]])
                if np.linalg.norm(o.p - over) > 0.008 and st["settle"] < 6:
                    return {"name": "carry the cube over the bin", "points": [over] * 4, "grippers": [-1.0] * 4}
                st["phase"] = "open"
            if st.get("released") is None:
                return {"name": "release over the bin", "points": [over] * RELEASE_STEPS, "grippers": [1.0] * RELEASE_STEPS}
            return {"name": "release over the bin", "points": [over] * 2, "grippers": [1.0] * 2}
        if self.name == "discard":
            st = self._pd
            if st is None:
                spot = o.p[:2].copy()
                gz = (self.grasp_z or 0.03) + 0.008
                low = np.array([spot[0], spot[1], gz])
                pts = line(o.p, low, 0.01)
                self._pd = {"released": None, "phase": "down"}
                return {"name": "put the unneeded cube back", "points": pts + [low] * RELEASE_STEPS,
                        "grippers": [-1.0] * len(pts) + [1.0] * RELEASE_STEPS}
            if st.get("released") is None:
                return {"name": "put the unneeded cube back", "points": [o.p.copy()] * 3, "grippers": [1.0] * 3}
            up = np.array([o.p[0], o.p[1], max(o.p[2], 0.12)])
            pts = line(o.p, up, FAST)[:4] or [o.p.copy()]
            return {"name": "rise after the release", "points": pts, "grippers": [1.0] * len(pts)}
        if self.name == "press":
            if self.button is None:
                return self._hold_plan(o, 8, -1.0)
            return self._press_plan(o)
        # pick stage
        if self._field_grasp is not None:
            return self._follow_grasp(o, self.level)
        if self.hold >= 3 and self.held:
            if self.carry >= LIFT_WAIT and self.max_rise < LIFT_RISE:
                self.carry = 0
                topp = o.p + [0, 0, LIFT_RISE + 0.02 - max(o.p[2] - self.grasp_z, 0)]
                pts = line(o.p, topp)
                return {"name": "lift the held cube", "points": pts, "grippers": [-1.0] * len(pts)}
            return None
        if self.hold > 0:
            return None
        if not self.aligned and self.tracker.moving() and self.level == 0:
            # hand-over in the board frame: the field brings the TCP over the moving target first
            t = self.tracker.by_key[self.target]
            tp = self.tracker.pos(self.target)
            aim = np.array([tp[0], tp[1], t.top + APPROACH])
            if np.linalg.norm(o.p[:2] - tp) < ALIGN_XY and abs(o.p[2] - aim[2]) < ALIGN_Z:
                self.aligned = True
                self.events_pending.append(f"aligned over target {self.target} at step {o.step}: hand-over")
                return None
            pts = line(o.p, aim, FAST)[:4]
            pts = pts + [aim] * (4 - len(pts))
            return {"name": "align over the moving target", "points": self._mv(pts), "grippers": [1.0] * 4}
        if self.exits < (2 if self.level == 0 else 1) and self.hover < HOVER_MAX:
            return None
        self.exits, self.hover = 0, 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        self._field_grasp = {"phase": "descend"}
        return self._follow_grasp(o, self.level)
