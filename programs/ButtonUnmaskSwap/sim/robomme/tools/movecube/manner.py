"""Read the demonstrated MoveCube manner from the robot's own proprioception during the demonstration.

Evidence tool of the compile step, used by tools/movecube/prepare_extra.py.

The demonstration is executed by the benchmark's planner on the same robot before control; its eef and finger
readings come back in the reset observation lists. Each manner closes the gripper differently
(MoveCube.py:403-580, utils/subgoal_planner_func.py):
  grasp_putdown : closes on the 4 cm cube (one finger ~0.02 m), lifts it, opens over the target.
  gripper_push  : closes on nothing (finger ~0) at cube height behind the cube, pushes, opens.
  peg_push      : closes on the 2 cm peg (finger ~0.01 m), lifts to 0.2 m, then sweeps at table height.
The finger widths follow from the object sizes in the source (cube half size 0.02, peg radius 0.01);
the boundaries below sit half-way between them and were verified on demonstration readings.
"""
from __future__ import annotations

import numpy as np

# Finger opening of one finger, in metres.
CLOSED_BELOW = 0.037        # below this the gripper counts as closed (0.04 = open)
NOTHING_MAX = 0.005         # closed on nothing
PEG_MAX = 0.015             # closed on the peg (2 cm diameter -> ~0.010)
CUBE_MAX = 0.030            # closed on the cube (4 cm -> ~0.020)


def closures(eef: np.ndarray, finger: np.ndarray, min_len: int = 5) -> list[dict]:
    """Find the closures of the gripper and describe what the arm did during each.

    Args:
        eef: End-effector pose per demonstration frame, shape (T, >=3); columns 0-2 are xyz in metres.
        finger: Finger opening per frame in metres, shape (T,).
        min_len: Minimum closure length in frames.

    Returns:
        One dict per closure with the frame range [start, end), the settled finger opening (median of the
        second half), the end-effector z at the start and its min / max, and the xy start, end and travel.
    """
    closed = finger < CLOSED_BELOW
    segs, i, n = [], 0, len(finger)
    while i < n:
        if not closed[i]:
            i += 1
            continue
        j = i
        while j < n and closed[j]:
            j += 1
        if j - i >= min_len:
            hold = finger[i:j]
            settled = float(np.median(hold[len(hold) // 2:]))
            p = eef[i:j, :3]
            segs.append({"start": i, "end": j, "finger": round(settled, 4),
                         "z_start": round(float(p[0, 2]), 3), "z_max": round(float(p[:, 2].max()), 3),
                         "z_min": round(float(p[:, 2].min()), 3),
                         "xy_start": [round(float(v), 3) for v in p[0, :2]],
                         "xy_end": [round(float(v), 3) for v in p[-1, :2]],
                         "xy_travel": round(float(np.linalg.norm(p[-1, :2] - p[0, :2])), 3)})
        i = j
    return segs


def holds(seg: dict) -> str:
    """Classify what a closure holds from its settled finger opening: nothing, peg, cube or unclear."""
    f = seg["finger"]
    if f < NOTHING_MAX:
        return "nothing"
    if f < PEG_MAX:
        return "peg"
    if f < CUBE_MAX:
        return "cube"
    return "unclear"


def classify(eef: np.ndarray, finger: np.ndarray) -> tuple[str, list[dict]]:
    """Return the rule reading of the manner and the closures it was read from.

    A closure on the peg means peg_push, else a closure on the cube means grasp_putdown, else a closure on
    nothing means gripper_push; otherwise the manner is "unknown".
    """
    segs = closures(eef, finger)
    for s in segs:
        s["holds"] = holds(s)
    kinds = [s["holds"] for s in segs]
    if "peg" in kinds:
        return "peg_push", segs
    if "cube" in kinds:
        return "grasp_putdown", segs
    if "nothing" in kinds:
        return "gripper_push", segs
    return "unknown", segs


def describe(eef: np.ndarray, finger: np.ndarray) -> str:
    """Return the demo_proprio.txt text: every closure and, on the last line, the rule reading of the manner."""
    manner, segs = classify(eef, finger)
    lines = [f"demonstration frames: {len(finger)}; finger opening min {finger.min():.4f} max {finger.max():.4f}",
             "closures of the gripper (frame range, settled finger opening, eef z at start / min / max, xy travel):"]
    for s in segs:
        lines.append(f"  frames {s['start']}-{s['end']}: finger {s['finger']:.4f} ({s['holds']}), z {s['z_start']:.3f}"
                     f" / {s['z_min']:.3f} / {s['z_max']:.3f}, xy {s['xy_start']} -> {s['xy_end']} ({s['xy_travel']:.3f} m)")
    lines.append(f"rule reading of the manner: {manner}")
    return "\n".join(lines)
