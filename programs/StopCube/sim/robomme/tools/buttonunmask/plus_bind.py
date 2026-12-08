"""RoboMME-Plus ButtonUnmask: mechanical cross-check of the reset compile, and the model binding of remembered cubes
(the second model call, made only when the mechanical binding has issues).

check_compile(comp, wrist_regions, goal) -> list of disagreement strings (empty: agreed):
  the button is a wrist region at button height (top 0.026-0.042 m) and the only one there if the table is empty;
  the target spec equals the instruction parsed mechanically (tasks.buttonunmask_plus.parse_targets).
mechanical_compile(wrist_regions, goal) -> a compile decision without a model (fallback when the call fails).
model_bind(...) -> a callable for ButtonUnmaskPlusField(rebind=...) that writes a binding dump (keyframes with cube
  ids, the memory table, the target spec) and asks the model for the cube ids of every spec entry.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

BUTTON_TOP = (0.026, 0.042)


def _button_regions(wrist_regions):
    return [r for r in wrist_regions if r["kind"] == "raised" and BUTTON_TOP[0] < r["top_z"] < BUTTON_TOP[1]
            and max(r["half_extent"][:2]) < 0.06]


def check_compile(comp: dict, wrist_regions: list, goal: str) -> list:
    from tasks.buttonunmask_plus import parse_targets
    reg = {r["id"]: r for r in wrist_regions}
    issues = []
    b = comp.get("button")
    cand = _button_regions(wrist_regions)
    # a button whose base and cap are separate regions (Plus hard, button_colors): either id names the button
    same = b in reg and any(np.linalg.norm(np.array(reg[b]["centre"][:2]) - np.array(c["centre"][:2])) < 0.015 for c in cand)
    if not same:
        issues.append(f"button {b} is not a wrist region at button height (top 0.026-0.042 m)")
    elif len(cand) == 1 and np.linalg.norm(np.array(reg[b]["centre"][:2]) - np.array(cand[0]["centre"][:2])) >= 0.015:
        issues.append(f"the only wrist region at button height is {cand[0]['id']}, not {b}")
    spec = [{"colour": str(t.get("colour", "")).lower(), "all": bool(t.get("all"))} for t in comp.get("targets", [])]
    words = parse_targets(goal)
    if spec != words:
        issues.append(f"the instruction parses to {words}; the decision's targets are {spec}")
    return issues


def mechanical_compile(wrist_regions: list, goal: str) -> dict:
    from tasks.buttonunmask_plus import parse_targets
    cand = _button_regions(wrist_regions)
    # the button stands near the robot (original: around (-0.2, 0)); prefer the candidate nearest to it
    cand.sort(key=lambda r: np.linalg.norm(np.array(r["centre"][:2]) - [-0.2, 0.0]))
    return {"button": cand[0]["id"] if cand else None, "targets": parse_targets(goal),
            "notes": "mechanical decision (no model answer)"}


def model_bind(skill: Path, out_root: Path, instruction: str, log, timeout=60, retries=1):
    """Return the rebind callable of the field (see the module docstring); usage is appended to `calls`."""
    calls = []

    def rebind(memory, spec, groups, issues, step):
        import compile_codex
        d = out_root / "ep0"
        d.mkdir(parents=True, exist_ok=True)
        frames = memory.keyframes()
        if not frames:
            return None
        frames[0][1].save(d / "front.png")
        (frames[1][1] if len(frames) > 1 else frames[0][1]).save(d / "overlay.png")
        extra = []
        for k, (_, im) in enumerate(frames[2:], start=3):
            im.save(d / f"key{k}.png")
            extra.append(f"key{k}.png")
        caps = "\n".join(f"Image {k}: {cap}" for k, (cap, _) in enumerate(frames, start=1))
        (d / "meta.json").write_text(json.dumps({"task": "ButtonUnmask", "task_goal": [instruction]}))
        (d / "regions.txt").write_text(memory.table() + "\n")
        (d / "binding.txt").write_text(
            f"Images:\n{caps}\n\nTarget entries (from the instruction, in order): {json.dumps(spec)}\n"
            f"Mechanical binding by colour: {json.dumps(groups)}\nIts issues: {'; '.join(issues)}\n")
        args = argparse.Namespace(skill=Path(skill).resolve(), resets=out_root.resolve(),
                                  model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"), effort="medium",
                                  extra_images=extra, extra_text=["binding.txt"], timeout=timeout, retries=retries,
                                  backoff=5.0)
        t = time.time()
        _, _, out, usage = compile_codex.compile_one(args, 0)
        calls.append(dict(usage, step=step, wall=round(time.time() - t, 1)))
        log(f"  model binding at step {step}: {out} ({time.time() - t:.1f} s)")
        if "error" in out:
            return None
        ids = {c.id for c in memory.cubes()}
        res = []
        got = out.get("groups", [])
        for k, s in enumerate(spec):
            g = got[k] if k < len(got) else {}
            res.append([int(i) for i in g.get("ids", []) if int(i) in ids])
        if all(not g for g in res):
            return None
        # members of a group are lifted nearest to the robot base first (as the mechanical binding)
        from tasks.buttonunmask_plus import BASE
        cub = {c.id: c for c in memory.cubes()}
        for k, s in enumerate(spec):
            if s["all"]:
                res[k].sort(key=lambda i: float(np.linalg.norm(cub[i].xy - BASE)))
        return res

    rebind.calls = calls
    return rebind
