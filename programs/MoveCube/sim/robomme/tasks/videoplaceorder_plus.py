"""Task field for RoboMME(-Plus) VideoPlaceOrder: place the named cube on the disk it was placed on k-th in the video.

The disks are identical and exchange places during the conditioning video (many times in Plus), so the compile
step follows the k-th placement's disk to its position at the reset frame (tools/videoplaceorder/order_tracks.py
+ one model decision, tools/videoplaceorder/vpo_compile.py). From then on the task is the same as
VideoPlaceButton's: carry the named cube to one known disk among identical ones, release it there and retreat
upward. The field is therefore the VideoPlaceButton field (tasks/videoplacebutton.py) on the VideoPlaceOrder
decision:

  stage pick    : goal 5 cm above the named cube; bumps on the other cubes
  stage place   : goal above the compiled disk while carrying; low bumps on the other disks, bumps on the other
                  cubes; tight workspace; place timeout (the field lowers the cube over the disk and opens)
  stage retreat : after the release on the disk, goal 10 cm above the release point, gripper kept open
                  (Plus public rule: release the object and retreat upward after placement)
Premise (checked on every step, no model call): the disks stay on the places seen at the reset frame
(tasks/vpb_premises.py). A break holds the release; exchanges, a target seen standing and clean single
relocations are read mechanically; anything ambiguous goes to one model rebuild
(skills/sim/robomme/videoplaceorder/plus/rebuild). Holds are bounded by the episode's step limit.

Looking while holding (option `look`, default on; added for VideoPlaceOrder): while a premise break is open in
the place stage, the field carries the held cube to the pose the robot had at the start of control (the home
pose; every disk of the reset region table is seen from the front camera with the arm there) and waits there
until the disks settle, instead of hovering over the old target. Over the table the arm and the held cube hide
the disks that move under them: in the injection tests on the original RoboMME (work/fake/inj1) the three
wrong verdicts all came from a target disk that moved under the arm (a missed second exchange of a chain, a
relocation under the gripper read wrongly by the model rebuild, and a window closed after 40 quiet steps while
the hidden disk kept moving). The look is a free-space field primitive, no contact; it never runs when nothing
moves (no break, no change). The hold deadline is moved LOOK_RETURN steps earlier, for the way back.

Compiled decision (vpo_compile.py): {"cube", "other_cubes", "placement_order", "ordinal", "target",
"other_targets", "tracker_agrees", "notes", "decided_by": "model", "place_xy", "other_disk_xy", and the keys of
the VideoPlaceButton field: "target_cube", "place_target", "non_target_cubes", "button": None}.
"""
from __future__ import annotations

import numpy as np

from tasks.common import line
from tasks.videoplacebutton import VideoPlaceButtonField

LOOK_TOL = 0.02         # m; the gripper counts as at the look pose within this distance
LOOK_HOLD = 8           # steps of one waiting primitive at the look pose (the monitor is checked every step)
# Steps to come back from the look pose to a release: the line from a place goal (z ~0.1 m) to the home pose
# (z ~0.52 m) is about 40 steps at the field's 0.012 m per step.
LOOK_RETURN = 40


class VideoPlaceOrderPlusField(VideoPlaceButtonField):
    """Task field of VideoPlaceOrder on RoboMME-Plus (same arguments as VideoPlaceButtonField)."""

    def __init__(self, compiled: dict, regions: list, instruction: str, look: bool = True, **kw):
        for k, src in (("target_cube", "cube"), ("place_target", "target"), ("non_target_cubes", "other_cubes")):
            compiled.setdefault(k, compiled.get(src))
        compiled.setdefault("button", None)
        super().__init__(compiled, regions, instruction, **kw)
        self.look = look
        self.home = None              # TCP position at the first observation (start of control)
        self.looking = False
        self.looks = []               # (step the look started, step the window closed)
        if self.look and self.monitor is not None and self.monitor.step_limit is not None:
            self.monitor.step_limit = int(self.monitor.step_limit) - LOOK_RETURN

    def ledger(self) -> dict:
        led = super().ledger()
        led["looks"] = self.looks
        return led

    def update(self, o) -> list:
        if self.home is None:
            self.home = o.p.copy()
        was_open = self.monitor is not None and self.monitor.open
        ev = super().update(o)
        if self.looking and not (self.monitor is not None and self.monitor.open):
            self.looking = False
            self.looks[-1][1] = int(o.step)
            self._changed = True      # leave the look: drop the rest of the waiting plan, query the policy anew
            ev.append("window closed: leaving the look pose")
        elif self.look and not was_open and self.monitor is not None and self.monitor.open and self.name == "place":
            self._changed = True      # a break opened: drop the policy's remaining chunk, the look starts next step
        return ev

    def forced_plan(self, o):
        """Field primitives of VideoPlaceButton, plus the look while a premise break is open in the place stage."""
        if self.look and self.name == "place" and self.monitor is not None and self.monitor.open \
                and not self.monitor.final and self.home is not None and self.hold_steps > 0:
            if not self.looking:
                self.looking = True
                self.looks.append([int(o.step), None])
            if np.linalg.norm(o.p - self.home) > LOOK_TOL:
                pts = line(o.p.copy(), self.home)
                return {"name": "look: carry the held cube to the home pose while the disks move",
                        "points": pts, "grippers": [-1.0] * len(pts)}
            return {"name": "look: wait at the home pose until the disks settle", "points": [self.home.copy()] * LOOK_HOLD,
                    "grippers": [-1.0] * LOOK_HOLD}
        return super().forced_plan(o)
