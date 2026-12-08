"""Cross-check the PickHighlight compile decisions against the reset region table (pure Python, no model call).

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Checks that every id exists, that the cubes are raised regions, and that the button is a grey region not
listed as a cube. For every disputed layout it writes ep<i>/disagreement.txt, which is shown to the model in
one second call whose answer is used; for an undisputed layout it deletes a stale file. It never edits
compiled.json.
"""
import json
import sys
from pathlib import Path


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


def check(c, reg, goal):
    """Return the issues found in decision `c` (an empty list if it agrees with the region table)."""
    issues = []
    if c.get("button") not in reg:
        return [f"button {c.get('button')} is not an id of the region table"]
    bad = [x for x in c.get("cubes", []) if x not in reg or reg[x]["kind"] != "raised"]
    if bad:
        issues.append(f"cube ids {bad} are not raised regions of the table")
    if c["button"] in c.get("cubes", []):
        issues.append("the button is listed as a cube")
    if reg[c["button"]]["colour"] not in ("grey", "gray", "white", "black"):
        issues.append(f"button region {c['button']} is {reg[c['button']]['colour']}; buttons are grey")
    return issues


if __name__ == "__main__":
    n = sum(report(d, i, check(c, reg, goal), c) for i, d, c, reg, goal in episodes(sys.argv[1], sys.argv[2]))
    print(f"CROSSCHECK disagreements: {n}")
