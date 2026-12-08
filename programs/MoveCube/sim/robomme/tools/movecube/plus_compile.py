#!/usr/bin/env python3
"""Compile step of MoveCube-Plus: evidence tool, one model call, mechanical cross-check, a second call on a dispute.

  1. plus_evidence.run(dump): closures, the object taken, method measurements, both layouts read from RGB-D.
  2. Model call (skills/sim/robomme/movecube/plus/compile_prompt.md, compiled.schema.json): method + the execution
     tool label; the images are the reset frame, exec_overlay.png, demo_overlay.png and plus_sheet.jpg.
  3. Cross-check: the model's method against the mechanical reading, and that the method's object exists in the
     execution layout (ball / cue / a hand tool of that kind). A dispute writes disagreement.txt and makes one
     second call, whose answer is used.
Writes compiled.json = {method, exec_tool, ..., evidence: <plus_evidence.json summary>, crosscheck: {...}}.
Usage: plus_compile.py <dump root containing ep0/> [skill dir]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import plus_evidence  # noqa: E402

SKILL = HERE.parents[3] / "skills" / "sim" / "robomme" / "movecube" / "plus"
METHODS = ("hook", "poke", "scoop", "ball", "cue")


def _args(skill: Path, dump_root: Path, retries=None):
    extra = json.loads((skill / "compile.json").read_text())
    return argparse.Namespace(
        skill=skill.resolve(), resets=dump_root.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="medium", extra_images=extra["extra_images"], extra_text=extra["extra_text"],
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries,
        backoff=float(os.environ.get("COMPILE_BACKOFF", 20)))


def tool_index(label, ev):
    if not isinstance(label, str) or not label.upper().startswith("T"):
        return None
    try:
        k = int(label[1:])
    except ValueError:
        return None
    return k if 0 <= k < len(ev["exec_scene"]["tools"]) else None


def check(out, ev):
    """Disagreements between the model's decision and the mechanical evidence (list of strings)."""
    issues = []
    m = out.get("method")
    rd = ev.get("reading")
    if rd in METHODS and m != rd:
        issues.append(f"the evidence tool reads the method as {rd} ({'; '.join(ev.get('reading_why', []))}), the answer says {m}")
    sc = ev["exec_scene"]
    if m == "ball" and sc["ball"] is None:
        issues.append("method ball, but no ball was found in the execution layout")
    if m == "cue" and sc["cue"] is None:
        issues.append("method cue, but no cue was found in the execution layout")
    if m in ("hook", "poke", "scoop"):
        k = tool_index(out.get("exec_tool"), ev)
        if k is None:
            issues.append(f"method {m}, but exec_tool {out.get('exec_tool')!r} names no hand tool of the execution layout "
                          f"(labels T0..T{len(sc['tools']) - 1})")
        else:
            g = sc["tools"][k]["kind_guess"]
            if g not in (m, "unknown"):
                issues.append(f"exec_tool {out.get('exec_tool')} has a head that reads as {g}, not {m}")
    if out.get("confident") is False:
        issues.append("the answer is marked not confident")
    return issues


def compile_dump(dump_root: Path, log=print, skill: Path = SKILL):
    import compile_codex
    d = Path(dump_root) / "ep0"
    t = time.time()
    ev = plus_evidence.run(d)
    log(f"evidence: {time.time() - t:.1f} s; reading {ev['reading']} ({'; '.join(ev['reading_why'])}); exec tools "
        f"{[x['kind_guess'] for x in ev['exec_scene']['tools']]}, ball {ev['exec_scene']['ball'] is not None}, "
        f"cue {ev['exec_scene']['cue'] is not None}, ramp {ev['exec_scene']['ramp'] is not None}")
    # the generic region table / overlay of dump_reset are replaced by the MoveCube-Plus scene reading
    shutil.copy(d / "exec_overlay.png", d / "overlay.png")
    (d / "regions.txt").write_text("Execution layout read from the reset frame (world metres):\n"
                                   + plus_evidence.scene_text(ev["exec_scene"]) + "\n")
    args = _args(skill, Path(dump_root))
    t = time.time()
    _, _, out, u1 = compile_codex.compile_one(args, 0)
    usage = [u1]
    if "error" in out:
        raise RuntimeError(f"no model decision: {out}")
    issues = check(out, ev)
    final = out
    if issues:
        (d / "disagreement.txt").write_text("A mechanical check disputes the first answer; look again and answer:\n- "
                                            + "\n- ".join(issues) + f"\nFirst answer: {json.dumps(out)}\n")
        (d / "compiled.json").replace(d / "compiled_first.json")
        args.extra_text = list(args.extra_text) + ["disagreement.txt"]
        _, _, final, u2 = compile_codex.compile_one(args, 0)
        usage.append(u2)
        if "error" in final:
            raise RuntimeError(f"no model decision on the second call: {final}")
    k = tool_index(final.get("exec_tool"), ev) if final.get("method") in ("hook", "poke", "scoop") else None
    if final.get("method") in ("hook", "poke", "scoop") and k is None:
        same = [i for i, x in enumerate(ev["exec_scene"]["tools"]) if x["kind_guess"] == final["method"]]
        k = same[0] if same else None
    c = dict(final, exec_tool_index=k, reading=ev["reading"],
             crosscheck={"issues": issues, "usage": usage, "first": out, "second_issues": check(final, ev) if issues else []})
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    log(f"compile: {time.time() - t:.1f} s, {len(usage)} call(s): method {out.get('method')}"
        + (f" -> second {final.get('method')} (issues {issues})" if issues else "") + f", exec tool {final.get('exec_tool')} "
        f"(index {k}) | {final.get('notes', '')[:160]}")
    return c, ev


if __name__ == "__main__":
    c, _ = compile_dump(Path(sys.argv[1]), skill=Path(sys.argv[2]) if len(sys.argv) > 2 else SKILL)
    print(json.dumps({k: v for k, v in c.items() if k != "crosscheck"}))
