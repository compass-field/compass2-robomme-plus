"""Cross-check the ButtonUnmask compile decisions against the instruction and the region table.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no numpy. For every episode it disputes it writes ep<i>/disagreement.txt, which is shown to the
model in one second call whose answer is used; for an undisputed episode it deletes a stale file. It never
edits compiled.json. The check can be wrong too, which is why the model makes the final decision.
Checks: ids exist; the number of targets equals the number of "hiding the <colour> cube" phrases; each target's
colour estimate matches the colour word in order; the button is a grey/white region about 3.4 cm high; targets,
non-targets and button are disjoint and together cover every raised region.
"""
import json
import re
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
    """Return the issues found in decision `c` (an empty list if it agrees with instruction and table)."""
    issues = []
    ids = [c.get("button")] + list(c.get("targets", [])) + list(c.get("non_target_cubes", []))
    bad = [x for x in ids if x not in reg]
    if bad:
        return [f"ids {bad} are not in the region table"]
    colours = re.findall(r"hiding the (\w+) cube", goal)
    if len(c["targets"]) != len(colours):
        issues.append(f"instruction names {len(colours)} cube(s) ({', '.join(colours)}), decision has {len(c['targets'])} target(s)")
    for k, (t, w) in enumerate(zip(c["targets"], colours)):
        if reg[t]["colour"] != w:
            issues.append(f"target {k + 1} should be the {w} cube; region {t} is estimated {reg[t]['colour']}")
    b = reg[c["button"]]
    if b["colour"] not in ("grey", "white") or not (0.025 < b["top_z"] < 0.045):
        issues.append(f"button region {c['button']} is {b['colour']} with top {b['top_z']:.3f} m (the button is grey/white, top 0.034)")
    if len(set(ids)) != len(ids):
        issues.append("button, targets and non-target cubes overlap")
    raised = {k for k, r in reg.items() if r["kind"] == "raised"}
    missing = raised - set(ids)
    if missing:
        issues.append(f"raised regions {sorted(missing)} are neither button, target nor non-target cube")
    return issues


if __name__ == "__main__":
    n = sum(report(d, i, check(c, reg, goal), c) for i, d, c, reg, goal in episodes(sys.argv[1], sys.argv[2]))
    print(f"CROSSCHECK disagreements: {n}")
