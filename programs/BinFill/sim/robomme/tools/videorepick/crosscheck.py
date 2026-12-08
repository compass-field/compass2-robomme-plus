"""Cross-check the VideoRepick compile decisions against the instruction, the region table and the tracker.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no numpy. The check reads the repeat count from the instruction, the button and the cubes from the
reset region table, and the target from the demonstration tracker (vr_tracks.json, the reset region the picked
track ended on; not compared when the tracker has no answer). For every episode in which it differs from the
model's decision it writes ep<i>/disagreement.txt, shown to the model in one second call whose answer is used;
it deletes a stale file and never edits compiled.json. The check can be wrong too (it trusts the tracking tool).
"""
import json
import re
import sys
from pathlib import Path

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def parse_repeat(instruction):
    """Return the number of repeated picks the instruction asks for, or None if no phrase matches."""
    m = re.search(r"for (\w+) times", instruction) or re.search(r"previously picked up (\w+) times", instruction) \
        or re.search(r"same cube (\w+) times", instruction)
    if m:
        return NUM.get(m.group(1))
    if "twice" in instruction:
        return 2
    if "picked up again" in instruction:
        return 1
    return None


def rule(d):
    """Return the rule reading of episode directory `d`; a key is None where the rule has no answer."""
    goal = json.loads((d / "meta.json").read_text())["task_goal"][0]
    regs = json.loads((d / "regions.json").read_text())
    f = d / "vr_tracks.json"
    tr = json.loads(f.read_text()) if f.exists() else {}
    cubes = [r["id"] for r in regs if r["kind"] == "raised" and r["colour"] in ("red", "green", "blue")
             and 0.03 < r["top_z"] < 0.06]
    buttons = [r["id"] for r in regs if r["kind"] == "raised" and r["colour"] in ("white", "grey")
               and 0.025 < r["top_z"] < 0.04]
    target = tr.get("picked_final_region") if tr.get("ok") else None
    return {"target_cube": target, "button": buttons[0] if len(buttons) == 1 else None,
            "repeat": parse_repeat(goal), "non_target_cubes": None if target is None else
            sorted(i for i in cubes if i != target)}


def main():
    """Cross-check every episode of the range given on the command line."""
    root, span = Path(sys.argv[1]), sys.argv[2]
    a, _, b = span.partition("-")
    for i in range(int(a), int(b or a) + 1):
        d = root / f"ep{i}"
        # Only first decisions are checked; an episode that already had its second call keeps its record.
        if not (d / "compiled.json").exists() or (d / "compiled_first.json").exists():
            continue
        c = json.loads((d / "compiled.json").read_text())
        r = rule(d)
        mine = dict(c, non_target_cubes=sorted(c.get("non_target_cubes", [])))
        bad = [k for k in ("target_cube", "button", "repeat", "non_target_cubes")
               if r[k] is not None and mine.get(k) != r[k]]
        f = d / "disagreement.txt"
        if bad:
            f.write_text("A mechanical cross-check of your first answer disagrees on: " + ", ".join(
                f"{k} (you said {mine.get(k)}, the check reads {r[k]})" for k in bad)
                + ". The check can be wrong too (it trusts the tracking tool). Look again at the frames and give your "
                "final answer; keep your first answer if the frames support it.\n")
            print(f"ep{i}: disagrees on " + ", ".join(bad))
        else:
            f.unlink(missing_ok=True)
            print(f"ep{i}: agrees" + ("" if r["target_cube"] is not None else " (tracker has no answer for the target)"))


if __name__ == "__main__":
    main()
