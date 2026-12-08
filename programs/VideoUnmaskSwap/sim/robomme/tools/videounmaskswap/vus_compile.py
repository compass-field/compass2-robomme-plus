"""Compile step of RoboMME-Plus VideoUnmaskSwap (COMPASS2): which inventory cubes must be uncovered, in order.

The evidence tool (plus_video.py) numbers every cube seen before the containers came down and tracks the
containers through the video, so the decision needed from the model is only the instruction -> inventory mapping
(colour words, "all containers hiding X cubes" whose count is not stated, objects that are not cubes). One model
call (skills/sim/robomme/videounmaskswap/plus/compile_prompt.md) on the inventory sheet and table; the mechanical
reading `mechanical_targets` cross-checks it; a disagreement gets one second call that sees the disagreement, and
its answer is used.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

import compile_codex

WORD = re.compile(r"\b(?:hiding|hides|hide|covering|covers|cover|concealing|conceals|over|under) (?:the |a |an )?(\w+) "
                  r"(?:cube|block)(s?)\b", re.I)


def instruction_steps(instruction: str):
    """[(colour, all?)] in instruction order: "hiding the red cube" -> ("red", False); "hiding green cubes" ->
    ("green", True)."""
    return [(m.group(1).lower(), bool(m.group(2))) for m in WORD.finditer(instruction or "")]


def _same(a, b):
    g = {"white", "grey", "gray"}
    p = {"purple", "magenta", "violet"}
    return a == b or (a in g and b in g) or (a in p and b in p)


def mechanical_targets(instruction: str, cubes: list):
    """Inventory ids by colour name only; None for a step whose colour matches no cube or (singular) several."""
    out = []
    for colour, every in instruction_steps(instruction):
        ids = [c["id"] for c in cubes if _same(c["colour"], colour)]
        if not ids or (not every and len(ids) != 1):
            return None, f"{'all ' if every else ''}{colour}: inventory has {len(ids)} object(s) of that colour name"
        out += ids if every else ids[:1]
    return out, ""


REF_RGB = {"red": (200, 30, 30), "green": (40, 160, 60), "blue": (30, 60, 200), "yellow": (220, 200, 30),
           "orange": (230, 120, 20), "purple": (130, 50, 170), "pink": (230, 120, 170), "white": (225, 225, 225),
           "grey": (130, 130, 130), "gray": (130, 130, 130), "black": (25, 25, 25), "brown": (120, 70, 30),
           "cyan": (40, 200, 210), "magenta": (200, 40, 180), "violet": (140, 60, 200)}


def heuristic_targets(instruction: str, cubes: list):
    """Fallback without a model decision: colour names, else the cube whose measured RGB is closest to the named
    colour. Returns (ids, notes) or (None, why)."""
    steps = instruction_steps(instruction)
    if not steps or not cubes:
        return None, "no 'hiding the <colour> cube' step in the instruction" if not steps else "empty inventory"
    out, notes = [], []
    for colour, every in steps:
        ids = [c["id"] for c in cubes if _same(c["colour"], colour) and c["id"] not in out]
        if not ids:
            ref = np.array(REF_RGB.get(colour, (128, 128, 128)), float)
            free = [c for c in cubes if c["id"] not in out]
            if not free:
                break
            best = min(free, key=lambda c: float(np.linalg.norm(np.asarray(c["rgb"], float) - ref)))
            ids = [best["id"]]
            notes.append(f"{colour}: nearest RGB {best['id']} ({best['colour']})")
        elif not every and len(ids) > 1:
            notes.append(f"{colour}: {len(ids)} objects, first taken")
        out += ids if every else ids[:1]
    return (out or None), "; ".join(notes)


def model_call(d: Path, prompt: str, text: str, images: list, schema: Path, tag: str, retries=None, timeout=None):
    """One model call (the broker COMPASS_LLM_BROKER, else the local codex CLI; same flags as compile_codex).

    Writes d/<tag>_input.txt, d/<tag>_answer.json, d/<tag>_usage.json. Returns (answer or {"error": ...}, usage).
    """
    import subprocess
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    full = f"{prompt}\n{text}"
    (d / f"{tag}_input.txt").write_text(full + "\n\nImages: " + ", ".join(Path(i).name for i in images) + "\n")
    model = os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
    timeout = int(timeout or os.environ.get("COMPILE_TIMEOUT", 150))
    retries = int(os.environ.get("COMPILE_RETRIES", 3)) if retries is None else retries
    backoff = float(os.environ.get("COMPILE_BACKOFF", 20))
    tmp = d / f"{tag}_answer.tmp.json"
    t0 = time.time()
    usage, out, rc, attempts = {}, None, None, 0
    for attempts in range(1, retries + 2):
        if attempts > 1:
            time.sleep(min(backoff * (attempts - 1), 120))
        tmp.unlink(missing_ok=True)
        broker = os.environ.get("COMPASS_LLM_BROKER")
        try:
            if broker:
                stdout, stderr, rc, output = compile_codex.broker_call(broker, full, [Path(i) for i in images], Path(schema),
                                                                       model, "medium", timeout, f"{d.name}.{tag}.try{attempts}")
                if output is not None:
                    tmp.write_text(output)
            else:
                cmd = ["codex", "exec", "-m", model, "-c", 'model_reasoning_effort="medium"', "--skip-git-repo-check",
                       "--ephemeral", "-s", "read-only", "--json", "--output-schema", str(schema), "-o", str(tmp)]
                for i in images:
                    cmd += ["-i", str(i)]
                p = subprocess.run(cmd + ["-"], input=full, capture_output=True, text=True, cwd=str(d), timeout=timeout)
                stdout, stderr, rc = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired:
            stdout, stderr, rc = "", "timeout", -1
        for line in (stdout or "").splitlines():
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("type") == "turn.completed":
                usage = e.get("usage", {})
        try:
            out = json.loads(tmp.read_text())
            break
        except Exception as exc:
            out = {"error": repr(exc), "stderr": (stderr or "")[-400:]}
    usage.update(wall_s=round(time.time() - t0, 1), model=model, effort="medium", returncode=rc, attempts=attempts)
    (d / f"{tag}_usage.json").write_text(json.dumps(usage))
    tmp.unlink(missing_ok=True)
    (d / f"{tag}_answer.json").write_text(json.dumps(out, indent=1))
    return out, usage


def check(ans: dict, instruction: str, cubes: list):
    """Mechanical cross-check of a decision; returns a list of issues (empty: agrees)."""
    ids = {c["id"] for c in cubes}
    t = ans.get("targets", [])
    issues = []
    if not isinstance(t, list) or not t:
        return ["no targets in the decision"]
    if any(x not in ids for x in t):
        return [f"ids {[x for x in t if x not in ids]} are not in the inventory"]
    if len(set(t)) != len(t):
        issues.append("an object is listed twice")
    if not instruction_steps(instruction):
        return issues                       # wording without "hiding the <colour> cube": no mechanical reading
    mech, why = mechanical_targets(instruction, cubes)
    if mech is None:
        steps = instruction_steps(instruction)
        if not any(s[1] for s in steps) and len(t) != len(steps):
            issues.append(f"the instruction names {len(steps)} pick(s), the decision lists {len(t)}")
        return issues
    # compare step by step; an "all" step is compared as a set
    k = 0
    for colour, every in instruction_steps(instruction):
        n = sum(1 for c in cubes if _same(c["colour"], colour)) if every else 1
        want, got = mech[k:k + n], t[k:k + n]
        if (sorted(want) != sorted(got)) if every else (want != got):
            issues.append(f"step '{'all ' if every else ''}{colour}': colour names give {want}, the decision gives {got}")
        k += n
    if len(t) != len(mech):
        issues.append(f"colour names give {len(mech)} pick(s) {mech}, the decision lists {len(t)}")
    return issues


def compile_vus(d: Path, instruction: str, cubes: list, skill: Path, log, inventory_text: str | None = None,
                extra_images=None):
    """One model call, the cross-check, a second call on a disagreement. Writes d/compiled.json and returns it.

    inventory_text: the inventory table shown to the model (default: plus_video.describe_inventory; VideoUnmask
    passes its own, tools/videounmask/vu_video.describe_inventory). extra_images: more images after inventory.png
    (VideoUnmaskSwap: raw frames before the drop when an evidence check failed)."""
    from plus_video import describe_inventory
    prompt = (Path(skill) / "compile_prompt.md").read_text()
    text = f"Instruction: {instruction}\n\nInventory:\n{inventory_text or describe_inventory(cubes)}\n"
    images = [d / "inventory.png"] + [Path(x) for x in (extra_images or [])]
    t0 = time.time()
    a1, u1 = model_call(d, prompt, text, images, Path(skill) / "compiled.schema.json", "compile1")
    usage = [u1]
    if "error" in a1:
        raise RuntimeError(f"no model decision: {a1}")
    issues = check(a1, instruction, cubes)
    final = a1
    if issues:
        text2 = text + ("\nA mechanical check of the colour names disagrees with a first answer (the check can be wrong "
                        "too; decide again from the image):\n" + "".join(f"- {x}\n" for x in issues)
                        + f"First answer: {json.dumps(a1)}\nYour answer is used as given.\n")
        a2, u2 = model_call(d, prompt, text2, images, Path(skill) / "compiled.schema.json", "compile2")
        usage.append(u2)
        final = a1 if "error" in a2 else a2      # no second decision: the first one stands
    log(f"compile: {time.time() - t0:.1f} s, {len(usage)} call(s): targets {final.get('targets')}"
        + (f" (first answer {a1.get('targets')} disputed: {issues})" if issues else "") + f" | notes {final.get('notes', '')[:160]}")
    c = dict(final, crosscheck={"issues": issues, "usage": usage, "first": a1,
                                "mechanical": mechanical_targets(instruction, cubes)[0]})
    (Path(d) / "compiled.json").write_text(json.dumps(c, indent=1))
    return c
