"""Cross-check the InsertPeg compile decisions against the demonstration evidence and the region geometry.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no numpy. Compares the model's decision with the demonstration evidence (demo_evidence.json:
grasp point and insertion side from the robot's own recorded readings) and with the region geometry. For every
disputed episode it writes ep<i>/disagreement.txt, which is shown to the model in one second call whose answer
is used; for an undisputed episode it deletes a stale file. It never edits compiled.json. The check can be
wrong too, since it relies on the evidence tool.
"""
import json
import math
import sys
from pathlib import Path


def episodes(root, span):
    """Yield (index, episode directory, compiled decision, region table keyed by id) for every undecided episode.

    Only episodes whose first decision has not had its second call yet (no compiled_first.json) are yielded.
    """
    a, _, b = span.partition("-")
    for i in range(int(a), int(b or a) + 1):
        d = Path(root) / f"ep{i}"
        if (d / "compiled.json").exists() and not (d / "compiled_first.json").exists():
            yield i, d, json.loads((d / "compiled.json").read_text()), \
                {r["id"]: r for r in json.loads((d / "regions.json").read_text())}


def report(d, i, issues, c):
    """Write ep<i>/disagreement.txt for a disputed decision, or delete a stale one; return True if disputed."""
    f = d / "disagreement.txt"
    if issues:
        f.write_text("A mechanical check disagrees with a first decision for this episode (it can be wrong too; "
                     "decide again from the images):\n" + "".join(f"- {x}\n" for x in issues)
                     + f"First decision: {json.dumps(c)}\n")
        print(f"ep{i}: " + "; ".join(issues))
    else:
        f.unlink(missing_ok=True)
    return bool(issues)


def dxy(a, b):
    """Return the xy distance (m) between the centres of two regions."""
    return math.hypot(a["centre"][0] - b["centre"][0], a["centre"][1] - b["centre"][1])


def check(c, reg, d):
    """Return the issues found in decision `c` of episode directory `d` (an empty list if it agrees).

    A grasp_end or insert_end of 0 means that peg end is not in the region table; its id is then not checked.
    """
    ids = [x for x in [c["grasp_end"], c["insert_end"]] if x != 0] + [c["box"]] + list(c.get("other_peg_ends", []))
    bad = [x for x in ids if x not in reg]
    if bad:
        return [f"ids {bad} are not in the region table"]
    issues = []
    if len(set(ids)) != len(ids):
        issues.append("a region id is used twice")
    for k, xy in (("grasp_end", "grasp_xy"), ("insert_end", "insert_xy")):
        if c[k] != 0 and math.hypot(reg[c[k]]["centre"][0] - c[xy][0], reg[c[k]]["centre"][1] - c[xy][1]) > 0.01:
            issues.append(f"{xy} {c[xy]} is not the centre of region {c[k]}")
    gap = math.hypot(c["grasp_xy"][0] - c["insert_xy"][0], c["grasp_xy"][1] - c["insert_xy"][1])
    if not 0.03 < gap < 0.08:
        issues.append(f"grasp_xy and insert_xy are {gap:.3f} m apart; the two ends of one peg are about 0.05 m apart")
    if c["grasp_end"] and c["insert_end"] and reg[c["grasp_end"]]["colour"] == reg[c["insert_end"]]["colour"]:
        issues.append("grasp_end and insert_end have the same colour; the two ends of one peg differ in colour")
    f = d / "demo_evidence.json"
    if f.exists():
        ev = json.loads(f.read_text())
        gp = ev.get("grasp_point")
        if gp and math.hypot(gp[0] - c["grasp_xy"][0], gp[1] - c["grasp_xy"][1]) > 0.03:
            issues.append(f"the robot's recorded grasp point {gp} is "
                          f"{math.hypot(gp[0] - c['grasp_xy'][0], gp[1] - c['grasp_xy'][1]):.3f} m from grasp_xy {c['grasp_xy']}")
        elif not ev.get("grasp_not_in_table") and ev.get("grasp_region") is not None and ev["grasp_region"] != c["grasp_end"]:
            issues.append(f"the robot's recorded grasp point {ev.get('grasp_point')} is nearest region {ev['grasp_region']}, "
                          f"decision says grasp_end {c['grasp_end']}")
        if ev.get("side") and ev["side"] != c["side"]:
            issues.append(f"the robot's recorded position while inserting was at y {ev.get('insert_dy'):+.3f} m from the box "
                          f"(side {ev['side']}), decision says side {c['side']}")
    return issues


if __name__ == "__main__":
    n = sum(report(d, i, check(c, reg, d), c) for i, d, c, reg in episodes(sys.argv[1], sys.argv[2]))
    print(f"CROSSCHECK disagreements: {n}")
