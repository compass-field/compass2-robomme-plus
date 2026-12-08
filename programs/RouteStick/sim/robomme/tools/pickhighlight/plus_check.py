"""RoboMME-Plus PickHighlight: mechanical cross-check of the reset compile, and the model binding of highlighted cubes
(a second model call, made only when the highlight votes are not clear).

check_compile(comp, wrist_regions, goal) -> list of disagreement strings (empty: agreed):
  the button is a wrist region at button height (top 0.026-0.042 m, white/grey); the final-press flag equals the
  instruction read mechanically (tasks.pickhighlight_plus.wants_final_press).
mechanical_compile(wrist_regions, goal) -> a compile decision without a model (fallback when the call fails).
model_bind(...) -> a callable for PickHighlightPlusField(rebind=...) that writes a binding dump (highlight frames
  with the tracked cube ids drawn, the vote table) and asks the model which cubes stand on a white disk.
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
            and max(r["half_extent"][:2]) < 0.06 and r["colour"] in ("white", "grey", "black")]


def check_compile(comp: dict, wrist_regions: list, goal: str) -> list:
    from tasks.pickhighlight_plus import wants_final_press
    reg = {r["id"]: r for r in wrist_regions}
    issues = []
    b = comp.get("button")
    cand = _button_regions(wrist_regions)
    same = b in reg and any(np.linalg.norm(np.array(reg[b]["centre"][:2]) - np.array(c["centre"][:2])) < 0.015 for c in cand)
    if not same:
        issues.append(f"button {b} is not a white/grey wrist region at button height (top 0.026-0.042 m); "
                      f"such regions: {[c['id'] for c in cand]}")
    if bool(comp.get("final_press")) != wants_final_press(goal):
        issues.append(f"the instruction reads as final press {wants_final_press(goal)}; the decision says "
                      f"{bool(comp.get('final_press'))}")
    return issues


def mechanical_compile(wrist_regions: list, goal: str) -> dict:
    from tasks.pickhighlight_plus import wants_final_press
    cand = _button_regions(wrist_regions)
    cand.sort(key=lambda r: -r["n_pixels"])
    return {"button": cand[0]["id"] if cand else None, "final_press": wants_final_press(goal),
            "notes": "mechanical decision (no model answer)"}


def keyframes(memory, tracker, max_images=3, scale=3):
    """Highlight frames with every tracked cube's id drawn at its place: [(caption, PIL image)]."""
    from PIL import Image, ImageDraw, ImageFont
    from perception import project
    try:
        font = ImageFont.load_default(size=24)
    except TypeError:
        font = ImageFont.load_default()
    out = []
    steps = sorted(memory.store)
    pick = [steps[len(steps) // 2]] if steps else []
    for s in pick:
        for cam, (rgb, ext, K) in memory.store[s].items():
            im = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.BILINEAR)
            dr = ImageDraw.Draw(im)
            for t in tracker.tracks:
                uv = project(np.array([t.pos[0], t.pos[1], 0.04]), ext, K)
                if not (0 <= uv[0] < rgb.shape[1] and 0 <= uv[1] < rgb.shape[0]):
                    continue
                u, v = uv[0] * scale, uv[1] * scale
                dr.text((u + 10, v - 30), str(t.key), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            out.append((f"{cam} camera at step {s} (highlight shown)", im))
    return out[:max_images]


def model_bind(skill: Path, out_root: Path, instruction: str, log, timeout=60, retries=1):
    """Return the rebind callable of the field (see the module docstring); usage is appended to `calls`."""
    calls = []

    def rebind(memory, tracker, targets, issues, step):
        import compile_codex
        d = out_root / "ep0"
        d.mkdir(parents=True, exist_ok=True)
        frames = keyframes(memory, tracker)
        if not frames:
            return None
        frames[0][1].save(d / "front.png")
        (frames[1][1] if len(frames) > 1 else frames[0][1]).save(d / "overlay.png")
        caps = "\n".join(f"Image {k}: {cap}" for k, (cap, _) in enumerate(frames[:2], start=1))
        (d / "meta.json").write_text(json.dumps({"task": "PickHighlight", "task_goal": [instruction]}))
        _, _, table = memory.bind([t.key for t in tracker.tracks])
        (d / "regions.txt").write_text("\n".join(f"cube {r['key']}: on a full white ring in {r['hit']} of {r['seen']} "
                                                 f"judged highlight frames" for r in table) + "\n")
        (d / "binding.txt").write_text(f"Images:\n{caps}\n\nMechanical binding: {targets}\nIts issues: {'; '.join(issues)}\n")
        args = argparse.Namespace(skill=Path(skill).resolve(), resets=out_root.resolve(),
                                  model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"), effort="medium",
                                  extra_images=[], extra_text=["binding.txt"], timeout=timeout, retries=retries,
                                  backoff=5.0)
        t = time.time()
        _, _, out, usage = compile_codex.compile_one(args, 0)
        calls.append(dict(usage, step=step, wall=round(time.time() - t, 1)))
        log(f"  model binding at step {step}: {out} ({time.time() - t:.1f} s)")
        if "error" in out:
            return None
        keys = {t.key for t in tracker.tracks}
        res = [int(i) for i in out.get("highlighted", []) if int(i) in keys]
        return res or None

    rebind.calls = calls
    return rebind
