"""Task field for RoboMME ButtonUnmaskSwap: press both buttons, then lift the container hiding the named cube.

An episode names one or two cubes, and their containers are lifted in that order. Identical containers
are swapped during control, so the field tracks them from the front RGB-D frames.

Information timing (robomme_env/ButtonUnmaskSwap.py, utils/statechange.py):
  reset frame       : cubes and the two buttons are visible, no containers  -> bound at compile time
  steps ~32         : identical containers drop onto the cubes (one extra, empty one with 4 containers)
  steps 64 + 50 i   : 1-3 pairwise swaps of 50 steps each, during control  -> ContainerTracker below
  after the swaps   : containers static; each cube sits under the container that first covered it

Compiled once before control (skills/sim/robomme/buttonunmaskswap, one model decision per layout):
  {"buttons": [id, id], "targets": [cube ids in instruction order], "non_target_cubes": [ids], "notes"}
The ids refer to the region table of the reset frame.

Stages k of the field state z = (k, m):
  press0       : target potential 5 cm above the first button (option follow: the button nearer to the
                 measured gripper); a press of either button is accepted and decides which one remains
  press1       : target potential 5 cm above the remaining button; non-target bump on the pressed one (a
                 second press of the same button does not count)
  wait         : both buttons pressed but the containers still move: the field holds the arm still
  pick/putdown : the VideoUnmask field (tasks/videounmask.py) over the tracked final container positions,
                 with workspaces that exclude the non-target bump cores and the target container
                 re-localised by its top face before each pick query (GuardedUnmaskField)
Field primitives: push the button after a press timeout, hold still while the containers move, and the
VideoUnmask pick retry ladder and put-down release.
Stage ledger m: pressed buttons and who pressed them, tracker state (initial slots, cube bindings, final
slots), and the pick ledger. Transitions use only the measured end-effector position, finger opening and
the front RGB-D frame; zero VLM queries in the control loop. Pressing and grasping inside W_k are left to
the policy.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from perception import backproject
from tasks.common import APPROACH, FIELD_CONTACT, MARGIN, line, region
from tasks.videounmask import VideoUnmaskField

CONT_TOP = 0.075            # container top (measured from still recordings)
CONT_HALF = 0.026           # container half width from the top face (measured 0.023-0.027)
BUTTON_TOP = 0.034          # button top height, metres
SWAP_FIRST_END = 114        # first swap ends at step 64 + 50 (episode clock = control steps, no demonstration)
SWAP_LAST_END = 214         # at most three swaps (config_hard swap_max = 3)
STATIC_STEPS = 30           # containers unmoved this long after the first swap end -> swaps are over


def detect_containers(o, z_lo=0.060, z_hi=0.085, x_min=-0.15, min_px=8):
    """Detect container top faces: pixels whose back-projected height lies in the container-top band.

    Pixels higher than any container (the arm) are excluded before labelling, so an arm seen next to a
    container in the image does not merge with it.

    Args:
        o: The current observation (front depth and extrinsic).
        z_lo, z_hi: Height band of the container tops, world z, metres.
        x_min: Smallest world x considered, metres (excludes the robot side of the table).
        min_px: Smallest top face kept, in pixels.

    Returns:
        A list of (world xy centroid, pixel count) pairs.
    """
    w = backproject(o.depth, o.extrinsic)
    z = w[..., 2]
    ok = np.isfinite(z) & (z > z_lo) & (z < z_hi) & (w[..., 0] > x_min) & (w[..., 0] < 0.35) & (np.abs(w[..., 1]) < 0.35)
    lab, n = ndimage.label(ok, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        k = int(m.sum())
        if k >= min_px:
            out.append((w[m][:, :2].mean(0), k))
    return out


class ContainerTracker:
    """Online tracker of identical containers through the swaps (constant-velocity global assignment).

    Tracks start from the first frame after the containers came down that shows at least as many
    containers as cubes and the same count on three consecutive frames. Frames with a different count
    (containers overlapping in the image, the arm in the band) are skipped. Positions are a permutation
    of the initial slots after every swap, so the final position of each track is snapped to the nearest
    initial slot.
    """

    def __init__(self, cube_xy: dict, min_count: int):
        self.cube_xy = cube_xy                   # cube key -> xy at reset (the key is stored as a track's "colour")
        self.min_count = min_count
        self.tracks = None                       # list of dicts: pos, vel, t, colour, start
        self.slots = None                        # initial container positions (xy)
        self._pending = []
        self.skipped = 0
        self.valid = 0
        self.last_motion = None
        self.done = False
        self.max_cost = 0.0
        self.history = []
        self.events = []

    def step(self, o):
        """Update the tracks with the containers detected in one front RGB-D frame."""
        if self.done:
            return
        dets = detect_containers(o)
        xy = [d[0] for d in dets]
        t = o.step
        if self.tracks is None:
            if len(xy) < self.min_count:
                self._pending = []
                return
            self._pending.append(xy)
            if len(self._pending) < 3 or len({len(p) for p in self._pending[-3:]}) != 1:
                return
            self.tracks = [{"pos": p.copy(), "vel": np.zeros(2), "t": t, "colour": None, "start": p.copy()} for p in xy]
            self.slots = [p.copy() for p in xy]
            for colour, c in self.cube_xy.items():
                d = [np.linalg.norm(tr["pos"] - c) for tr in self.tracks]
                j = int(np.argmin(d))
                if d[j] < 0.03:
                    self.tracks[j]["colour"] = colour
            self.events.append(f"tracker started at step {t} with {len(xy)} containers; colours "
                               + ", ".join(f"{tr['colour']}@({tr['pos'][0]:+.3f},{tr['pos'][1]:+.3f})" for tr in self.tracks))
            return
        if len(xy) != len(self.tracks):
            self.skipped += 1
            return
        self.valid += 1
        pred = [tr["pos"] + tr["vel"] * (t - tr["t"]) for tr in self.tracks]
        cost = np.array([[np.linalg.norm(p - d) for d in xy] for p in pred])
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            tr = self.tracks[i]
            self.max_cost = max(self.max_cost, float(cost[i, j]))
            tr["vel"] = (xy[j] - tr["pos"]) / max(t - tr["t"], 1)
            tr["pos"], tr["t"] = xy[j].copy(), t
        # Measure motion over a 10-step window: per-step motion is tiny near the ends of a smoothstep swap.
        now = np.array([tr["pos"] for tr in self.tracks])
        self.history.append((t, now))
        while self.history and self.history[0][0] < t - 10:
            self.history.pop(0)
        if float(np.max(np.linalg.norm(now - self.history[0][1], axis=1))) > 0.003:
            self.last_motion = t
        quiet_since = self.last_motion if self.last_motion is not None else 0
        if (t >= SWAP_FIRST_END and self.last_motion is not None and t - quiet_since >= STATIC_STEPS) or t >= SWAP_LAST_END + STATIC_STEPS:
            self.done = True
            for tr in self.tracks:
                d = [np.linalg.norm(tr["pos"] - s) for s in self.slots]
                k = int(np.argmin(d))
                tr["snap_err"] = float(d[k])
                if d[k] < 0.03:
                    tr["pos"] = self.slots[k].copy()
            self.events.append(f"containers static since step {quiet_since}, tracking done at step {t} "
                               f"(valid frames {self.valid}, skipped {self.skipped}, max assignment cost {self.max_cost:.3f}); "
                               + ", ".join(f"{tr['colour']}->({tr['pos'][0]:+.3f},{tr['pos'][1]:+.3f}) snap {tr['snap_err']:.3f}"
                                           for tr in self.tracks))

    def summary(self):
        """Return the tracker state for the stage ledger."""
        if self.tracks is None:
            return {"started": False}
        return {"started": True, "done": self.done, "valid": self.valid, "skipped": self.skipped,
                "max_cost": round(self.max_cost, 3),
                "tracks": [{"colour": tr["colour"], "start": np.round(tr["start"], 3).tolist(),
                            "end": np.round(tr["pos"], 3).tolist()} for tr in self.tracks]}


class GuardedWorkspace(Workspace):
    """Policy workspace W_k that excludes the cores of the stage's non-target bumps.

    `field.chunk_decision` only requires a chunk that starts inside W_k to stay inside it, so without this
    exclusion a policy chunk could end on a neighbouring container that lies within the 6 cm (+2 cm margin)
    radius and lift it together with the target.
    """

    def __init__(self, centre, radius, z_max, bumps):
        super().__init__(centre, radius, z_max)
        self.bumps = bumps

    def contains(self, p, margin: float = 0.0):
        """Return whether `p` is in the cylinder and outside every bump core (u >= 1)."""
        ok = super().contains(p, margin)
        for b in self.bumps:
            ok = ok & (b.u(p) >= 1.0)
        return ok


class GuardedUnmaskField(VideoUnmaskField):
    """The VideoUnmask field with pick and put-down workspaces guarded by the non-target bumps."""

    guard = True
    relocalise = False

    def _build(self) -> Stage:
        st = super()._build()
        if self.guard:
            st.workspace = GuardedWorkspace(st.workspace.centre, st.workspace.radius, st.workspace.z_max, list(st.bumps))
        return st

    def before_query(self, o) -> list:
        """Re-localise the target container by its top face before each pick query (image predicate).

        A grasp attempt that does not lift the container can push it a few centimetres, and the next
        hand-over would then land beside it, over the uncovered cube. The update runs only while the open
        gripper is above the container-height band.

        Returns:
            Event strings for the run log.
        """
        if not self.relocalise or self.name != "pick" or self.hold_steps > 0 or o.p[2] < 0.12:
            return []
        t = self.targets[self.i]
        others = [c for c in self.others] + [c for k, c in enumerate(self.targets) if k != self.i]
        cands = []
        for xy, _ in detect_containers(o):
            d = float(np.linalg.norm(xy - t[:2]))
            if d < 0.08 and all(d < np.linalg.norm(xy - c[:2]) for c in others):
                cands.append((d, xy))
        if not cands:
            return []
        d, xy = min(cands, key=lambda c: c[0])
        if d < 0.008:
            return []
        self.targets[self.i] = np.array([xy[0], xy[1], t[2]])
        self._stage = self._build()
        return [f"target container {self.i} re-localised by {d:.3f} m"] if d > 0.015 else []


VU_PICK = "watch the video carefully, then pick up the container hiding the {c} cube"
VU_TWO = "watch the video carefully, then pick up the container hiding the {c0} cube, finally pick up another container hiding the {c1} cube"
# Stage prompt sets (option `prompts`). "task" = the full instruction in every stage. The others name only
# the current step in wordings of the benchmark's task goals (robomme_env/utils/task_goal.py): pick = the
# single-container VideoUnmask/VideoUnmaskSwap goal with the compiled colour; put-down = the two-container
# VideoUnmask goal; press = a press-only wording.
PROMPT_SETS = {
    "task": None,
    "a": {"press": "first press both buttons on the table", "pick": VU_PICK, "putdown": VU_TWO},
    "b": {"press": "first press the button", "pick": VU_PICK, "putdown": VU_TWO},
    "c": {"press": None, "pick": VU_PICK, "putdown": VU_TWO},       # press stages keep the full instruction
}


class ButtonUnmaskSwapField:
    """Task field of ButtonUnmaskSwap: press stages, a wait for the swaps to end, then the VideoUnmask pick
    and put-down stages over the tracked containers.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        press_z: Tip height over a button that counts as a press, metres.
        press_dwell: Steps inside the press workspace without a press before the press primitive.
        press_xy: Tip within this xy distance of a button centre counts as over it, metres.
        wait_still: Hold the arm still while the containers move.
        follow: Let the first press stage target the button nearer to the measured gripper.
        guard: Exclude the non-target bump cores from the pick and put-down workspaces.
        relocalise: Re-localise the target container before each pick query.
        press_closed: Count a press only with closed fingers.
        prompts: Key of PROMPT_SETS that selects the stage prompts.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, press_z: float = 0.033,
                 press_dwell: int = 64,
                 press_xy: float = 0.035, wait_still: bool = True,
                 follow: bool = True, guard: bool = True, relocalise: bool = True, press_closed: bool = False,
                 prompts: str = "a"):
        self.instruction = instruction
        # The compiled decision is used as given: the targets, the other cubes and the buttons are the region
        # ids the model chose. The instruction's colour words and the region table are only a cross-check; a
        # disagreement is logged (and resolved before control by a second model call), never overridden.
        self.target_ids = list(compiled["targets"])
        cube_ids = self.target_ids + [i for i in compiled.get("non_target_cubes", []) if i not in self.target_ids]
        self.cube_xy = {i: np.array(region(regions, i)["centre"][:2], dtype=float) for i in cube_ids}
        self.colours = [region(regions, i)["colour"] for i in self.target_ids]   # for the stage prompts
        self.check = []
        words = re.findall(r"hiding the (\w+) cube", instruction)
        if words != self.colours:
            self.check.append(f"cross-check: instruction names {words}, the compiled targets {self.target_ids} are "
                              f"{self.colours}; the compiled decision is used")
        self.buttons = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["buttons"]]
        if len(self.buttons) != 2:
            self.check.append(f"cross-check: the compiled decision names {len(self.buttons)} buttons, not two; used as is")
        self.buttons.sort(key=lambda b: -b[1])          # button with the larger y first
        if prompts not in PROMPT_SETS:
            raise ValueError(f"unknown prompt set {prompts}")
        self.prompt_set = PROMPT_SETS[prompts]
        ps = self.prompt_set or {}
        self.press_prompt = ps.get("press") or instruction
        # press_z: the evaluator counts a press at 5 mm button travel (utils/subgoal_evaluate_func.py);
        # measured offline, travel passes 5 mm at eef z 0.036-0.037 and the policy pushes to 0.025.
        self.press_z, self.press_xy, self.wait_still = press_z, press_xy, wait_still
        self.press_dwell, self.dwell = press_dwell, 0
        # follow: either order is accepted by the evaluator, so the first press stage targets whichever
        # button the policy heads for (the one nearer to the measured gripper), not a fixed one.
        self.follow, self.first = follow, 0
        self.guard, self.relocalise = guard, relocalise
        # press_closed: count a press only with closed fingers. With open fingers the button cap fits between
        # them, so the gripper tip can reach z 0.033 without moving the button.
        self.press_closed = press_closed
        self.presses_by = []
        self.pressed = []                                # indices into self.buttons, in press order
        self._press_who = "policy"
        self.press_log = []
        self.min_z_near = [1.0, 1.0]
        self.tracker = ContainerTracker(self.cube_xy, min_count=len(self.cube_xy))
        self.inner = None                                # VideoUnmaskField once the containers are bound
        self.name = "press0"
        self._changed = False
        self._stage = self._build()
        self._pending_events = list(self.check)

    # ---- field construction -------------------------------------------------
    def _slot_bumps(self):
        if self.tracker.tracks is not None:
            pts = [tr["pos"] for tr in self.tracker.tracks]
        else:
            pts = list(self.cube_xy.values())
        return [Bump(f"container{k}", np.array([p[0], p[1], CONT_TOP / 2]),
                     np.array([CONT_HALF + MARGIN, CONT_HALF + MARGIN, CONT_TOP / 2 + 0.07])) for k, p in enumerate(pts)]

    def _build(self) -> Stage:
        if self.name in ("press0", "press1"):
            remaining = [i for i in range(2) if i not in self.pressed]
            b = self.buttons[remaining[0] if self.name == "press1" or not self.follow else self.first]
            goal = b + [0, 0, APPROACH]
            bumps = self._slot_bumps()
            for i in self.pressed:
                p = self.buttons[i]
                # Centred on the table: the gripper is inside it right after the press, and leaving upward
                # must be downhill.
                bumps.append(Bump(f"pressed_button{i}", np.array([p[0], p[1], 0.0]), np.array([0.04, 0.04, 0.09])))
            return Stage(self.name, goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), bumps,
                         prompt=self.press_prompt, gripper=None)
        # Wait stage: hold above the button row.
        mid = np.mean(self.buttons, axis=0)
        goal = np.array([mid[0], mid[1], 0.25])
        return Stage("wait", goal, [0.06] * 3, Workspace(goal, 0.06, 0.40), self._slot_bumps(),
                     prompt=self.press_prompt, gripper=None)

    def stage(self) -> Stage:
        """Return the field of the current stage (of the inner VideoUnmask field once it is bound)."""
        return self.inner.stage() if self.inner is not None else self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        if self.inner is not None:
            changed = self.inner.stage_changed() or changed
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record, merged with the inner field's ledger once bound."""
        out = {"stage": self.stage().name, "pressed": self.pressed, "presses_by": self.presses_by, "press_log": self.press_log,
               "min_z_near_buttons": [round(z, 4) for z in self.min_z_near], "tracker": self.tracker.summary(),
               "grasps": []}
        if self.inner is not None:
            inner = self.inner.ledger()
            out.update({k: v for k, v in inner.items() if k != "stage"})
        return out

    def on_decision(self, dec):
        """Pass the chunk-test decision to the inner field once it is bound."""
        if self.inner is not None:
            self.inner.on_decision(dec)

    def before_query(self, o) -> list:
        """Run the inner field's image predicates before a policy query, once it is bound."""
        if self.inner is not None and hasattr(self.inner, "before_query"):
            return self.inner.before_query(o)
        return []

    def _bind(self):
        """Bind the tracked container positions and hand over to the VideoUnmask field.

        Returns:
            Event strings for the run log.
        """
        tracks = self.tracker.tracks
        regs, targets, others = [], [], []
        for k, tr in enumerate(tracks, start=1):
            regs.append({"id": k, "centre": [float(tr["pos"][0]), float(tr["pos"][1]), CONT_TOP],
                         "half_extent": [CONT_HALF, CONT_HALF, CONT_TOP / 2]})
        # Tracks carry the compiled cube region id they started on ("colour" key kept for the record format).
        by_id = {tr["colour"]: k for k, tr in enumerate(tracks, start=1) if tr["colour"] is not None}
        targets = [by_id[i] for i in self.target_ids if i in by_id]
        others = [k for k in range(1, len(tracks) + 1) if k not in targets]
        if self.guard or self.relocalise:
            cls = type("Field", (GuardedUnmaskField,), {"guard": self.guard, "relocalise": self.relocalise})
        else:
            cls = VideoUnmaskField
        ps = self.prompt_set
        cols = [c for i, c in zip(self.target_ids, self.colours) if i in by_id]
        putdown = self.instruction
        if ps and len(cols) == 2:
            putdown = ps["putdown"].format(c0=cols[0], c1=cols[1])
        self.inner = cls({"targets": targets, "non_targets": others}, regs, putdown, stage_prompts=False)
        if ps:
            self.inner.prompts = [ps["pick"].format(c=c) for c in cols]
            self.inner._stage = self.inner._build()
        self._changed = True
        return [f"containers bound: targets {targets} at " +
                ", ".join(f"({regs[t - 1]['centre'][0]:+.3f},{regs[t - 1]['centre'][1]:+.3f})" for t in targets)]

    # ---- transition predicates (measured feedback only) ---------------------
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        press0 -> press1 -> wait: the tip goes below `press_z` within `press_xy` of an unpressed button.
        wait -> pick: the container tracker is done (or a time limit after the last possible swap).
        The pick and put-down stages are then handled by the inner field.

        Returns:
            Event strings for the run log.
        """
        events, self._pending_events = self._pending_events, []
        was_started = self.tracker.tracks is not None
        n_before = len(self.tracker.events)
        self.tracker.step(o)
        events += self.tracker.events[n_before:]
        if not was_started and self.tracker.tracks is not None and self.inner is None:
            self._stage = self._build()                  # move the bumps to the tracked container positions
        if self.inner is not None:
            return events + self.inner.update(o)
        if self.name == "press0" and self.follow:
            near = int(np.argmin([np.linalg.norm(o.p[:2] - b[:2]) for b in self.buttons]))
            if near != self.first:
                self.first, self.dwell = near, 0
                self._stage = self._build()
                events.append(f"first press goal follows the policy to button {near} at step {o.step}")
        if self.name in ("press0", "press1"):
            self.dwell = self.dwell + 1 if self._stage.workspace.contains(o.p) else self.dwell
            for i, b in enumerate(self.buttons):
                if np.linalg.norm(o.p[:2] - b[:2]) < self.press_xy:
                    self.min_z_near[i] = min(self.min_z_near[i], float(o.p[2]))
                    if i not in self.pressed and o.p[2] < self.press_z and (not self.press_closed or o.finger < 0.01):
                        self.pressed.append(i)
                        self.presses_by.append(self._press_who)
                        self._press_who = "policy"
                        self.dwell = 0
                        self.press_log.append({"button": i, "step": o.step, "z": round(float(o.p[2]), 4)})
                        events.append(f"button {i} pressed (eef z {o.p[2]:.3f}, xy error "
                                      f"{np.linalg.norm(o.p[:2] - b[:2]):.3f}) at step {o.step}")
                        self.name = "press1" if len(self.pressed) == 1 else "wait"
                        self._changed = True
                        self._stage = self._build()
                        break
        if self.name == "wait" and self.tracker.done:
            events += self._bind()
        elif self.name == "wait" and o.step > SWAP_LAST_END + 2 * STATIC_STEPS:
            # The wait stage has no other exit: bind what is known (the tracks, or the cube slots if the
            # tracker never started) and log it.
            events.append(f"tracker not done at step {o.step} (started {self.tracker.tracks is not None}): binding anyway")
            if self.tracker.tracks is None:
                self.tracker.tracks = [{"pos": xy.copy(), "colour": c, "start": xy.copy()} for c, xy in self.cube_xy.items()]
            self.tracker.done = True
            events += self._bind()
        return events

    # ---- field primitives -----------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (press primitive, hold during the swaps, or the inner
        field's primitives), or None."""
        if self.inner is not None:
            return self.inner.forced_plan(o)
        if self.name in ("press0", "press1") and self.dwell >= self.press_dwell:
            # Stage timeout: press_dwell steps inside the press workspace without a press. The field pushes
            # the closed gripper down onto the button cap and comes back up.
            self.dwell = 0
            # Under COMPASS (fixed W_k) (COMPASS_FIELD_CONTACT=0) the runtime refuses this contact primitive,
            # so the next press is still the policy's.
            self._press_who = "field" if FIELD_CONTACT else "policy"
            b = self._stage.goal - [0, 0, APPROACH]
            low = np.array([b[0], b[1], 0.026])
            above = np.array([b[0], b[1], b[2] + APPROACH])
            pts = line(o.p.copy(), above) + line(above, low, 0.008) + [low] * 4 + line(low, above, 0.012)
            return {"name": "push the button", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "wait" and self.wait_still and not self.tracker.done:
            return {"name": "hold still while the containers move", "points": [o.p.copy()] * 8,
                    "grippers": [o.cmd_gripper] * 8}
        return None
