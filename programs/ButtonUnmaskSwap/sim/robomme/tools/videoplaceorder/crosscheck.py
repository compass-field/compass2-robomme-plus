"""Cross-check the VideoPlaceOrder compile decisions against the instruction, the region table and the tracker.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no numpy. For every episode it disputes it writes ep<i>/disagreement.txt, which is shown to the
model in one second call whose answer is used; for an undisputed episode it deletes a stale file. It never
edits compiled.json. The check can be wrong too, which is why the model makes the final decision.
Checks: ids exist and have the right kind, the cube colour is the instruction's colour, the ordinal is the
instruction's, target = placement_order[ordinal-1], and the target equals the demonstration tracker's answer.
"""
import json
import re
import sys
from pathlib import Path

# Ordinal words of the instruction ("the second target").
WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def episodes(root, span):
    """Yield the episodes of `span` whose first decision has not had its second call yet.

    Args:
        root: Layout dump directory of the task (contains ep<i>/).
        span: Episode range "<first>-<last>" or a single index.

    Yields:
        Tuples (index, episode directory, compiled decision, region table keyed by id, instruction).
    """
    a, _, b = span.partition("-")
    for i in range(int(a), int(b or a) + 1):
        d = Path(root) / f"ep{i}"
        if (d / "compiled.json").exists() and not (d / "compiled_first.json").exists():
            yield i, d, json.loads((d / "compiled.json").read_text()), \
                {r["id"]: r for r in json.loads((d / "regions.json").read_text())}, \
                json.loads((d / "meta.json").read_text())["task_goal"][0]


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


def tracker_order(d):
    """Return the tracker's placement order (final region ids, None for an unmatched entry) from order.txt.

    Returns None when order.txt is missing or has no placement-order line.
    """
    f = d / "order.txt"
    if not f.exists():
        return None
    m = re.search(r"placement order on targets \(tracker\):(.*)", f.read_text())
    if not m:
        return None
    return [None if x == "None" else int(x) for x in re.findall(r"region (\w+)", m.group(1))]


def check(c, reg, goal, d):
    """Return the issues found in decision `c` of episode directory `d` (empty if it agrees)."""
    ids = [c.get("cube"), c.get("target")] + c.get("other_cubes", []) + c.get("other_targets", []) + c.get("placement_order", [])
    bad = [x for x in ids if x not in reg]
    if bad:
        return [f"ids {bad} are not in the region table"]
    issues = []
    colour = re.search(r"place the (\w+) cube", goal)
    if colour and reg[c["cube"]]["colour"] != colour.group(1):
        issues.append(f"the instruction names the {colour.group(1)} cube, region {c['cube']} is {reg[c['cube']]['colour']}")
    word = re.search(r"the (first|second|third|fourth) target", goal)
    k = WORDS[word.group(1)] if word else None
    if k is not None and c.get("ordinal") != k:
        issues.append(f"the instruction says '{word.group(1)}' (ordinal {k}), decision says ordinal {c.get('ordinal')}")
    order = c.get("placement_order", [])
    if k is not None and (len(order) < k or order[k - 1] != c["target"]):
        issues.append(f"target {c['target']} is not entry {k} of the decision's own placement_order {order}")
    if c["target"] in c.get("other_targets", []):
        issues.append("the target is also listed among other_targets")
    tr = tracker_order(d)
    if tr is not None and k is not None:
        if len(tr) < k or tr[k - 1] is None:
            issues.append(f"the tracker found only the placement order {tr}, which has no entry {k}")
        elif tr[k - 1] != c["target"]:
            issues.append(f"the tracker's placement order is {tr}: entry {k} is region {tr[k - 1]}, decision says {c['target']}")
    return issues


if __name__ == "__main__":
    n = sum(report(d, i, check(c, reg, goal, d), c) for i, d, c, reg, goal in episodes(sys.argv[1], sys.argv[2]))
    print(f"CROSSCHECK disagreements: {n}")
