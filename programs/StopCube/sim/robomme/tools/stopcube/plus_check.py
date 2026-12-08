"""Mechanical cross-check of the RoboMME-Plus StopCube compile decision (pure Python, no model).

The check reads the visit k from the ordinal word of the instruction and binds the regions by geometry and colour:
target = the low disk regions (top below 0.026 m; ring pieces of one disk are merged), button = the grey/white
cube-sized raised region (cap top about 0.034 m), cube = the other cube-sized raised region (any colour). Plus moves
the button anywhere on the robot's side of the table and varies the cube and ring colours, so no fixed position or
colour of the cube or the ring is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tasks.stopcube_plus import bind_scene, parse_visit  # noqa: E402


def mechanical_compile(regions, goal):
    s = bind_scene(regions, None)
    return {"button": s["ids"]["button"], "cube": s["ids"]["cube"], "target": s["ids"]["target"],
            "visit": parse_visit(goal), "notes": "RULE: mechanical binding (no model answer)"
            + ("; the target is hidden under the cube" if s.get("target_hidden") else "")}


def check_compile(out, regions, goal):
    """Differences between a model answer and the mechanical reading (strings; empty if they agree)."""
    issues = []
    try:
        rule = mechanical_compile(regions, goal)
    except Exception as exc:
        return [f"the mechanical binding failed ({exc!r})"]
    ids = {r["id"] for r in regions}
    by = {r["id"]: r for r in regions}
    for key in ("button", "cube", "target"):
        v = out.get(key)
        if v not in ids:
            issues.append(f"{key}: id {v} is not in the region table")
            continue
        if key == "target":
            tc = np.asarray(by[rule["target"]]["centre"][:2]) if rule["target"] in by else None
            if rule["target"] == rule["cube"] and v == rule["cube"]:
                pass                    # the target is hidden under the cube: its region stands for both
            elif by[v]["top_z"] >= 0.026:
                issues.append(f"target: region {v} is not a low disk (top {by[v]['top_z']:.3f} m)")
            elif tc is not None and np.linalg.norm(np.asarray(by[v]["centre"][:2]) - tc) > 0.045:
                issues.append(f"target: your region {v}, the check reads the disk region {rule['target']}")
        elif rule[key] is not None and v != rule[key]:
            issues.append(f"{key}: your region {v}, the check reads region {rule[key]}")
    k = parse_visit(goal)
    if k is not None and out.get("visit") != k:
        issues.append(f"visit: your answer {out.get('visit')}, the ordinal word of the instruction reads {k}")
    return issues
