"""Scene composition per difficulty label, measured from our layout dumps (region table + tracker)."""
import json, glob, collections, filecmp
R = "${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass_field/resets/VideoPlaceButton"
c = collections.Counter()
for e in range(50):
    m = json.load(open(f"{R}/ep{e}/meta.json")); t = json.load(open(f"{R}/ep{e}/vpb_tracks.json"))
    regs = json.load(open(f"{R}/ep{e}/regions.json"))
    cubes = sum(r["colour"] in ("red", "green", "blue") and 0.03 < r["top_z"] < 0.06 for r in regs)
    c[(m.get("difficulty"), t["n_disks"], cubes, t["swap_window"] is not None)] += 1
print(sorted(c.items(), key=str))
same = [e for e in range(12, 50) if filecmp.cmp(f"{R}/ep{e}/regions.json", f"${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/step5/resets/VideoPlaceButton/ep{e}/regions.json", shallow=False)]
print("regions identical compass_field vs step5 for", len(same), "of 38")
