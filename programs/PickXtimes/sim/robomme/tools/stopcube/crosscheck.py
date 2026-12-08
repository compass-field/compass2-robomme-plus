"""Cross-check the StopCube compile decisions against a geometric binding of the regions (pure Python).

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

The check reads the visit k from the ordinal word of the instruction and binds the regions by geometry only:
target = the low wide region with the most pixels; cube = the cube-sized raised region whose distance to the
target is closest to 0.30 m (the cube's start distance from the target centre); button = the remaining
cube-sized raised region nearest (-0.2, 0). For every episode in which it differs from the model's decision it
writes ep<i>/disagreement.txt, shown to the model in one second call whose answer is used; it deletes a stale
file and never edits compiled.json. The check can be wrong too.
"""
import json
import math
import re
import sys
from pathlib import Path

# Ordinal words of the instruction: the visit k of the cube at which the button is pressed.
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
       "ninth": 9, "tenth": 10}
KEYS = ("button", "cube", "target", "visit")


def rule(regions, goal):
    """Bind button, cube and target by geometry and read the visit k from the instruction.

    Args:
        regions: Reset region table (list of region dicts; positions in metres, base frame).
        goal: Task instruction.

    Returns:
        Dict with the region ids of "button", "cube" and "target" and the ordinal "visit"; a value is None
        when the rule cannot bind it.
    """
    k = next((v for w, v in ORD.items() if re.search(rf"\b{w}\b", goal)), None)
    disks = [r for r in regions if r["top_z"] < 0.024 and max(r["half_extent"][:2]) > 0.025]
    target = max(disks, key=lambda r: r["n_pixels"]) if disks else None
    smalls = [r for r in regions if 0.025 < r["top_z"] < 0.045 and max(r["half_extent"][:2]) < 0.032]
    cube = button = None
    if target and smalls:
        tc = target["centre"][:2]
        cube = min(smalls, key=lambda r: abs(math.dist(r["centre"][:2], tc) - 0.3))
        rest = [r for r in smalls if r is not cube]
        if rest:
            button = min(rest, key=lambda r: math.dist(r["centre"][:2], (-0.2, 0.0)))
    idof = lambda r: r["id"] if r else None
    return {"button": idof(button), "cube": idof(cube), "target": idof(target), "visit": k}


def main():
    """Cross-check every episode of the range given on the command line."""
    root, span = Path(sys.argv[1]), sys.argv[2]
    a, _, b = span.partition("-")
    for i in range(int(a), int(b or a) + 1):
        d = root / f"ep{i}"
        # Only first decisions are checked; an episode that already had its second call keeps its record.
        if not (d / "compiled.json").exists() or (d / "compiled_first.json").exists():
            continue
        model = json.loads((d / "compiled.json").read_text())
        regions = json.loads((d / "regions.json").read_text())
        goal = json.loads((d / "meta.json").read_text())["task_goal"][0]
        r = rule(regions, goal)
        dis = [f"{k}: your answer {model.get(k)}, the check reads {r[k]}" for k in KEYS
               if r[k] is not None and model.get(k) != r[k]]
        f = d / "disagreement.txt"
        if dis:
            f.write_text(
                "A mechanical cross-check disagrees with your first answer "
                f"{json.dumps({k: model.get(k) for k in KEYS})}:\n" + "".join(f"- {x}\n" for x in dis)
                + "The check reads the ordinal word of the instruction and binds regions by geometry only (cube about "
                "0.30 m from the low wide disk, button the other cube-sized region); it can be wrong. Look again at "
                "the images and the table and give your final answer.\n")
            print(f"ep{i}: " + "; ".join(dis))
        else:
            f.unlink(missing_ok=True)
            print(f"ep{i}: agrees")


if __name__ == "__main__":
    main()
