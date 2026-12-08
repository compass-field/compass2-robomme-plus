"""Task field for RoboMME-Plus VideoUnmask (COMPASS2): uncover the containers hiding the named cubes, in order.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read): cubes
appear in waves during a 144-232 frame video and a container drops onto each wave; 5 (easy) to 14-16 (medium, hard)
static containers, many over nothing or over distractor colours; three ordered steps, "all containers hiding X
cubes" steps (2 each in the demonstrations: 3 or 5 pickups); two pillars in front of the front camera (medium,
hard); moving ring lights (hard).

The stage set is the VideoUnmaskSwap Plus field (tasks/videounmaskswap_plus.py: watch, pick_i with grasp check,
field put-down, look) on a StaticContainerTracker (tasks/plus_containers.py), with two additions:
  - stall in any pick state: the TCP has not moved for STALL steps and nothing is held, whoever drives it (the policy
    with the gripper commanded closed and the fingers stopped wide on a container edge: original ep 7 with injected
    ring lights, 300 steps; the ladder's descent blocked on a container rim at z 0.082: original ep 30, 500 steps;
    the inherited stall check covers only an open gripper without a field grasp): look (watch pose, gripper open,
    ladder reset), then pick again
  - after the last lift the field keeps lifting the held container to DONE_Z instead of holding it where the lift
    was counted (a container grasped lying on its side reached only z 0.145 at the counted rise)
"""
from __future__ import annotations

import numpy as np

from tasks.videounmaskswap_plus import VideoUnmaskSwapPlusField
from tasks.buttonunmaskswap_plus import line

STALL = 40          # steps without TCP motion (closed gripper, nothing held) before a look
DONE_Z = 0.30       # TCP height the field lifts the last container to
MIN_CONTAINER_Z = 0.035  # TCP height of a hold below which the policy holds an uncovered cube, not a container
                    # (injected tip, original ep 3: the policy grasped the red cube next to its tipped container at
                    # z 0.023 and the field counted it as the lift; containers are held at 0.045-0.072)
TIPPED_DROP = 0.013 # m; upright top 0.0735, the upward face of a container on its side 0.0605


class VideoUnmaskPlusField(VideoUnmaskSwapPlusField):
    """Task field of RoboMME-Plus VideoUnmask (see the module docstring); arguments as VideoUnmaskSwapPlusField."""

    MIN_GRASP_Z = MIN_CONTAINER_Z

    slip_ladder = False         # ladder re-grasp right after a slipped grasp: off (pool, v2: no fewer steps on original
                                # 0-49 / val, injected-tip suite 20/24 and 18/24 against 22/24 without it)

    def grasp_height(self, k):
        """A container on its side (tracker `tipped`) has its upward face 1.3 cm lower than an upright top."""
        t = self.tracker.by_key.get(k)
        return super().grasp_height(k) - (TIPPED_DROP if t is not None and getattr(t, "tipped", False) else 0.0)

    def update(self, o) -> list:
        ev = super().update(o)
        if (self.slip_ladder and self.name == "pick" and self.hold == 0 and self._field_grasp is None
                and any("no longer held" in e for e in ev)):
            # a slipped grasp: the next pick step is the ladder's (grasp pose, then the policy closes; the field
            # closes on the second slip if field contact is enabled) instead of the policy searching again
            # (Plus hard start s3: 80-130 steps of policy wandering after each slip)
            self.exits = max(self.exits, 2 if self.level == 0 else 1)
            self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "slip: ladder"})
            ev.append("premise: the grasp slipped: ladder re-grasp at the tracked container")
        if self.name == "pick" and self.hold == 0:
            h = getattr(self, "_still_hist", [])
            h.append(o.p.copy())
            self._still_hist = h[-STALL:]
            if (len(self._still_hist) == STALL and np.linalg.norm(self._still_hist[-1] - self._still_hist[0]) < 0.005
                    and max(np.linalg.norm(q - self._still_hist[0]) for q in self._still_hist) < 0.008):
                self._still_hist = []
                self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "stalled",
                                               "gripper": o.cmd_gripper, "field_grasp": self._field_grasp is not None})
                self.premise["looks"] += 1
                ev.append(f"premise: TCP stalled for {STALL} steps at {np.round(o.p, 3).tolist()} (gripper command "
                          f"{o.cmd_gripper:+.0f}, finger {o.finger:.4f}, field grasp {self._field_grasp}): look")
                self._go("look")
        else:
            self._still_hist = []
        return ev

    def forced_plan(self, o):
        if self.name == "done" and o.p[2] < DONE_Z - 0.01:
            top = np.array([o.p[0], o.p[1], DONE_Z])
            pts = line(o.p, top, 0.012)[:8]
            return {"name": "keep lifting the last container", "points": pts, "grippers": [-1.0] * len(pts)}
        return super().forced_plan(o)
