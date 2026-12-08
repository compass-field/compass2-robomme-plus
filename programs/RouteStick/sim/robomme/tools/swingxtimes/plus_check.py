"""SwingXtimes Plus compile helpers: the instruction rules, the mechanical scene reading of the reset frame, the
cross-check of the model's decision and the mechanical decision used when no model call answers.

No model call and no simulator access here; inputs are the reset observation (front + wrist RGB-D) and the wrist
region table of the layout dump.

Scene reading (reset frame; the wrist camera looks down on the whole table from the start pose):
  - target disks: flat blobs (tasks/plus_disks.py) of at least DISK_MIN m^2 without a raised top inside them;
    the robot's right is the smaller world y;
  - cubes: top faces in the cube band (tasks/plus_cubes.cube_detections) that are not the button;
  - button: a raised top in the cube band that stands on a flat base plate (a flat blob of BTN_PLATE m^2 around it)
    or, failing that, the raised top with the least saturated colour.
"""
from __future__ import annotations

import re

import numpy as np

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "once": 1, "twice": 2}
COLOURS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "white", "black", "grey", "gray",
           "brown", "magenta")
HUES = {"red": 30.0, "green": 150.0, "blue": -90.0}      # chromaticity hue (tasks/plus_cubes.hue_sat) of the cubes
DISK_MIN = 0.0035           # m^2; an unoccluded ring covers 0.0049-0.0057 m^2, the button plate 0.0036-0.0045 m^2
BTN_PLATE = (0.0015, 0.0050)


def parse_instruction(text: str) -> dict:
    """Colour word, number of swings and start side from the instruction (Plus and original wordings).

    Plus:     "pick up the red cube, move it to the right-side target and then to the left-side target, repeating
               this right-to-left swing motion six times, then put down the cube and press the button to stop"
    Original: "pick up the red cube, move it to the top of the right-side target, then move it to the top of the
               left-side target, repeating this back and forth motion two times, finally press the button to stop"
    """
    t = (text or "").lower()
    colour = None
    m = re.search(r"pick up the (\w+) cube", t)
    if m:
        colour = m.group(1)
    else:
        for c in COLOURS:
            if re.search(rf"\b{c}\b", t):
                colour = c
                break
    n = None
    m = re.search(r"(\w+)\s+times", t)
    if m:
        w = m.group(1)
        n = WORDS.get(w, int(w) if w.isdigit() else None)
    elif re.search(r"\b(once|twice)\b", t):
        n = WORDS[re.search(r"\b(once|twice)\b", t).group(1)]
    m = re.search(r"\b(right|left)-to-(right|left)\b", t)
    if m and m.group(1) != m.group(2):
        start = m.group(1)
    else:
        m = re.search(r"\b(right|left)[- ]side target", t)
        start = m.group(1) if m else "right"
    return {"colour": colour, "n": n if n is not None else 1, "n_found": n is not None, "start": start,
            "plus_wording": "swing motion" in t or "put down the cube" in t}


def scene(o, log=None) -> dict:
    """Mechanical reading of the reset observation: disks (right/left), cubes (xy, hue) and the button.

    Returns:
        {"disks": {"right": xy, "left": xy} or partial, "cubes": [{"xy", "hue", "sat"}], "button": xy or None,
         "issues": [str]}
    """
    from tasks.plus_cubes import cube_detections, hue_sat
    from tasks.plus_disks import flat_blobs, flat_cells

    issues = []
    tops = cube_detections(o, colours=True)
    blobs = flat_blobs(flat_cells(o))
    for t in tops:
        t["hue"], t["sat"] = (None, 0.0) if t.get("col") is None else hue_sat(t["col"])
    button = None
    plate = []
    for t in tops:
        near = [b for b in blobs if np.linalg.norm(b["xy"] - t["xy"]) < 0.03 and BTN_PLATE[0] <= b["area"] <= BTN_PLATE[1]]
        if near:
            plate.append((t, near[0]))
    if plate:
        t, b = min(plate, key=lambda tb: tb[0]["sat"])
        button = np.asarray(t["xy"], dtype=float)
    elif tops:
        t = min(tops, key=lambda x: x["sat"])
        if t["sat"] < 0.2:
            button = np.asarray(t["xy"], dtype=float)
            issues.append("button without a visible base plate (least saturated top used)")
    if button is None:
        issues.append("no button found")
    cubes = [{"xy": np.asarray(t["xy"], dtype=float), "hue": t["hue"], "sat": t["sat"]} for t in tops
             if button is None or np.linalg.norm(np.asarray(t["xy"]) - button) > 0.03]
    disks = []
    for b in blobs:
        if b["area"] < DISK_MIN:
            continue
        if button is not None and np.linalg.norm(b["xy"] - button) < 0.05:
            continue
        if any(np.linalg.norm(b["xy"] - c["xy"]) < 0.035 for c in cubes):
            continue
        disks.append(b)
    disks.sort(key=lambda b: -b["area"])
    named = {}
    if len(disks) >= 2:
        a, b = sorted(disks[:2], key=lambda d: d["xy"][1])
        named = {"right": a["xy"], "left": b["xy"]}
        if len(disks) > 2:
            issues.append(f"{len(disks)} disk-like flat blobs (the two largest used)")
    elif len(disks) == 1:
        side = "right" if disks[0]["xy"][1] < 0 else "left"
        named = {side: disks[0]["xy"]}
        issues.append("only one target disk visible")
    else:
        issues.append("no target disk visible")
    if log:
        log("scene: disks " + ", ".join(f"{k} {np.round(v, 3).tolist()}" for k, v in named.items())
            + f"; cubes {[np.round(c['xy'], 3).tolist() + [None if c['hue'] is None else round(c['hue'])] for c in cubes]}"
            + f"; button {None if button is None else np.round(button, 3).tolist()}" + (f"; issues {issues}" if issues else ""))
    return {"disks": named, "cubes": cubes, "button": button, "issues": issues}


def colour_of(hue, sat) -> str | None:
    """Name of a cube colour from its chromaticity hue (None if unsaturated or far from every known hue)."""
    if hue is None or sat < 0.15:
        return None
    best = min(HUES, key=lambda k: abs((hue - HUES[k] + 180) % 360 - 180))
    return best if abs((hue - HUES[best] + 180) % 360 - 180) < 40 else None


def mechanical_cube(sc: dict, colour: str | None):
    """The cube of the named colour, or the only cube; None if ambiguous."""
    cubes = sc["cubes"]
    if not cubes:
        return None, "no cube found"
    match = [c for c in cubes if colour_of(c["hue"], c["sat"]) == colour]
    if len(match) == 1:
        return match[0]["xy"], ""
    if len(cubes) == 1:
        return cubes[0]["xy"], "single cube (colour not confirmed)"
    return None, f"{len(match)} cubes match colour {colour} among {len(cubes)}"


def region_xy(wregs, rid):
    for r in wregs:
        if r.get("id") == rid:
            return np.asarray(r["centre"][:2], dtype=float), r
    return None, None


def check_compile(out: dict, wregs: list, goal: str, sc: dict) -> list:
    """Disagreements between the model's decision and the mechanical readings."""
    rule = parse_instruction(goal)
    issues = []
    if rule["n_found"] and int(out.get("repeat", -1)) != rule["n"]:
        issues.append(f"your repeat {out.get('repeat')} differs from a reading of the instruction, which gives {rule['n']}")
    if str(out.get("start_side", "")).lower() != rule["start"]:
        issues.append(f"your start_side {out.get('start_side')} differs from a reading of the instruction, which gives "
                      f"{rule['start']}")
    cxy, creg = region_xy(wregs, out.get("target_cube"))
    if cxy is None:
        issues.append(f"target_cube {out.get('target_cube')} is not a wrist region id")
    else:
        mech, why = mechanical_cube(sc, rule["colour"])
        if mech is not None and np.linalg.norm(mech - cxy) > 0.03:
            issues.append(f"your target_cube {out.get('target_cube')} at {np.round(cxy, 3).tolist()} is not where the "
                          f"colour reading finds the {rule['colour']} cube ({np.round(mech, 3).tolist()})")
        if not any(np.linalg.norm(c["xy"] - cxy) < 0.03 for c in sc["cubes"]):
            issues.append(f"your target_cube {out.get('target_cube')} is not a cube-height object")
    bxy, _ = region_xy(wregs, out.get("button"))
    if bxy is None:
        issues.append(f"button {out.get('button')} is not a wrist region id")
    elif sc["button"] is not None and np.linalg.norm(bxy - sc["button"]) > 0.03:
        issues.append(f"your button {out.get('button')} at {np.round(bxy, 3).tolist()} is not the object standing on a "
                      f"base plate ({np.round(sc['button'], 3).tolist()})")
    return issues


def mechanical_compile(goal: str, sc: dict) -> dict:
    rule = parse_instruction(goal)
    cxy, why = mechanical_cube(sc, rule["colour"])
    return {"cube_xy": None if cxy is None else cxy.tolist(), "button_xy": None if sc["button"] is None else
            sc["button"].tolist(), "repeat": rule["n"], "start_side": rule["start"], "notes": "mechanical: " + why}
