#!/usr/bin/env python3
"""Merge the RouteStick model decision with the evidence the task field needs, and cross-check it.

Usage (from compile_rs.sh, after compile_codex.py): merge_rs.py <dump dir>/RouteStick <a-b|list> [--final]

Keeps the model's decision and adds the fitted target row (`slots`) from the evidence tools, the tracker
readings and the cross-check result. The model's route and sides are used as they are; a disagreement with the
trackers or the route rules is logged in `checks` and written to crosscheck.txt, which is shown to the model
in one second call. An episode without a model answer gets no compiled.json. With --final no second call is
requested. The last output line lists the episodes that need a second call: DISAGREE <list>.
"""
import json
import sys
from pathlib import Path


def parse_eps(text):
    """Parse an episode list such as "0-9,12,20-24" into episode indices."""
    eps = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        eps.extend(range(int(a), int(b or a) + 1))
    return eps


def side_words(route, sides):
    """Translate each move's arc side (+1 left / -1 right of travel) into "far" / "near" as seen in the image."""
    return ["far" if (b > a) == (s > 0) else "near" for a, b, s in zip(route[:-1], route[1:], sides)]


root = Path(sys.argv[1])
final = "--final" in sys.argv
disagree = []
for i in parse_eps(sys.argv[2]):
    d = root / f"ep{i}"
    src = d / "compiled.json"
    if not src.exists():
        print(f"ep{i}: NOT COMPILED (no model answer)")
        continue
    model = json.loads(src.read_text())
    if "slots" in model:                               # already merged: restore the raw model output
        model = json.loads((d / "compiled_model.json").read_text())
    (d / "compiled_model.json").write_text(json.dumps(model))
    rj = json.loads((d / "route.json").read_text())
    tip, red = rj["route_tip"], rj["route_red"]
    tsides = side_words(tip, rj["sides"])
    route, sides = model.get("route", []), model.get("sides", [])
    checks = []
    if len(sides) != len(route) - 1:
        checks.append(f"model gives {len(sides)} sides for {len(route) - 1} moves")
    if any(abs(a - b) != 1 for a, b in zip(route[:-1], route[1:])):
        checks.append("model route has non-neighbouring consecutive targets")
    if route and route[0] != rj["start"]:
        checks.append(f"model route starts at T{route[0]}, the tool is on T{rj['start']}")
    if route != tip:
        checks.append(f"model route {route} != tracker A {tip}")
    elif sides != tsides:
        checks.append(f"model sides {sides} != tracker A sides {tsides}")
    if route != red:
        checks.append(f"model route {route} != tracker B {red}")
    if tip != red:
        checks.append(f"trackers disagree: A {tip} B {red}")
    second = (d / "compiled_first.json").exists()
    merged = dict(model, slots=rj["slots"], tracker_tip=tip, tracker_sides=tsides, tracker_red=red,
                  start=rj["start"], checks=checks, second_call=second)
    src.write_text(json.dumps(merged))
    if checks and not second and not final:
        disagree.append(i)
        (d / "compiled_first.json").write_text(json.dumps(model))
        (d / "compile_usage_first.json").write_text((d / "compile_usage.json").read_text())
        (d / "crosscheck.txt").write_text(
            "A previous answer of yours for this episode was " + json.dumps(model) + ". A mechanical cross-check "
            "against the trackers and the rules found: " + "; ".join(checks) + ". Look at the demonstration "
            "frames again and give your final answer (it may keep the previous one if you are sure).\n")
    print(f"ep{i}: model {route} {sides} | A {tip} {tsides} | B {red} | {'; '.join(checks) or 'agree'}"
          f"{' (2nd call)' if second else ''} | notes: {model.get('notes', '')[:200]}")
print("DISAGREE " + ",".join(map(str, disagree)))
