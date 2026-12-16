"""The compile / rebuild model path of Compass2 (task-agnostic).

Two kinds of model call share one mechanism (compile_codex.compile_one through the LLM broker):

  compile   once per episode, before control, on the layout dump of the reset (front + overlay images, region
            table, the conditioning-video contact sheet and whatever evidence files the task's compile.json lists).
  rebuild   only when a premise breaks and the method's own evidence cannot resolve it (tasks/premises.py), on a
            dump of the kept window frames plus the mechanical reading as text.

A skill directory (skills/sim/robomme/<task>/ for compile, <task>/rebuild/ for rebuild) holds:
  compile_prompt.md       the prompt (the instruction and the region table are appended)
  compiled.schema.json    the JSON schema of the answer
  compile.json            optional {"extra_images": [...], "extra_text": [...]}: dump files shown in addition

Every call is appended to `calls` ({kind, wall_s, answer, usage}) for the run record; budget them per episode.
Calls never raise: a failed call returns None and the caller degrades (rebuild -> best guess; compile -> the
task's own fallback, finally the policy with the instruction).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import compile_codex
from plus_episode import write_layout_dump


def _args(skill: Path, resets: Path, retries: int, timeout: int | None = None, backoff: float = 15.0):
    extra = {}
    if (skill / "compile.json").exists():
        extra = json.loads((skill / "compile.json").read_text())
    return argparse.Namespace(
        skill=skill.resolve(), resets=resets.resolve(), model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort=extra.get("effort") or os.environ.get("COMPILE_EFFORT", "medium"), extra_images=extra.get("extra_images", []),
        extra_text=extra.get("extra_text", []), timeout=int(timeout or extra.get("timeout") or os.environ.get("COMPILE_TIMEOUT", 150)),
        retries=retries, backoff=backoff)


def call_skill(root: Path, skill: Path, log, calls: list, kind: str = "compile", retries: int = 2,
               max_calls: int | None = None):
    """One model call on the dump root/ep0 with `skill`; returns the answer dict or None (never raises)."""
    if max_calls is not None and len(calls) >= max_calls:
        log(f"model {kind}: call budget ({max_calls}) used up; no call")
        return None
    t = time.time()
    try:
        _, _, ans, usage = compile_codex.compile_one(_args(Path(skill), Path(root), retries), 0)
    except Exception as exc:       # noqa: BLE001
        ans, usage = {"error": repr(exc)}, {}
    calls.append({"kind": kind, "wall_s": round(time.time() - t, 1), "answer": ans, "usage": usage})
    log(f"model {kind} {len(calls)}: {time.time() - t:.1f} s: {json.dumps(ans)[:400]}")
    return None if (not isinstance(ans, dict) or "error" in ans) else ans


def obs_to_frame(step: int, o) -> dict:
    """A runtime.StepObs as a layout-dump frame."""
    return {"rgb": o.rgb, "depth": o.depth, "extrinsic": o.extrinsic, "finger": o.finger, "wrist": o.wrist,
            "eef": np.concatenate([np.asarray(o.p, dtype=float), np.full(3, np.nan)]),
            "joints": np.asarray(o.q, dtype=float), "src_index": step}


def write_window_dump(d: Path, window_frames: list, instruction: str, text: str, extra: dict | None = None,
                      task: str = "unknown"):
    """Dump (step, StepObs) window frames: the last frame is the 'reset' (current) frame the regions are read from;
    `text` goes to rebuild.txt (list it in the rebuild skill's compile.json extra_text)."""
    fr = [obs_to_frame(s, o) for s, o in window_frames]
    meta = {"source": "rebuild", "steps": [window_frames[0][0], window_frames[-1][0]]}
    meta.update(extra or {})
    write_layout_dump(Path(d), fr[:-1], fr[-1], instruction, extra=meta, task=task)
    (Path(d) / "rebuild.txt").write_text(text)


def rebuild_call(out: Path, window_frames: list, instruction: str, skill: Path, text: str, log, calls: list,
                 max_calls: int | None = None, task: str = "unknown"):
    """One rebuild call on a window. Returns (answer or None, regions of the current frame, dump dir)."""
    k = sum(1 for c in calls if c.get("kind") == "rebuild") + 1
    root = Path(out) / f"rebuild{k}"
    d = root / "ep0"
    try:
        write_window_dump(d, window_frames, instruction, text, task=task)
        regions = json.loads((d / "regions.json").read_text())
    except Exception as exc:       # noqa: BLE001
        log(f"rebuild dump failed: {exc!r}")
        return None, [], d
    return call_skill(root, skill, log, calls, kind="rebuild", retries=1, max_calls=max_calls), regions, d
