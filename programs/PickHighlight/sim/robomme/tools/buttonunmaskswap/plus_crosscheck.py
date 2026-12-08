"""Mechanical cross-check of the ButtonUnmaskSwap Plus compile decision (wrist region ids).

Checks: the target regions' colours match the instruction's colour words in order; the buttons are two regions at
button height (top 0.026-0.042 m); `cubes` is the set of cube-height regions (top 0.025-0.045 m) other than the
buttons. Returns a list of disagreement strings (empty: agreed). Pure Python.
"""
from __future__ import annotations

import re


def check(comp: dict, wrist_regions: list, goal: str) -> list:
    reg = {r["id"]: r for r in wrist_regions}
    issues = []
    words = re.findall(r"hiding the (\w+) cube", goal)
    tcol = [reg[i]["colour"] if i in reg else f"unknown id {i}" for i in comp.get("targets", [])]
    if tcol != words:
        issues.append(f"the instruction names {words} in order; the decision's target regions {comp.get('targets')} "
                      f"are {tcol} in the wrist region table")
    btn = comp.get("buttons", [])
    if len(btn) != 2 or any(i not in reg or not 0.026 < reg[i]["top_z"] < 0.042 for i in btn):
        issues.append(f"buttons {btn} are not two regions at button height (top 0.026-0.042 m)")
    cubes = {i for i, r in reg.items() if r["kind"] == "raised" and 0.025 < r["top_z"] < 0.045} - set(btn)
    if set(comp.get("cubes", [])) != cubes:
        issues.append(f"cubes {sorted(comp.get('cubes', []))} differ from the cube-height regions other than the "
                      f"buttons {sorted(cubes)}")
    return issues
