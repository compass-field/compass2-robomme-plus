"""Outcome of each release vs TCP xy offset to the target disk / nearest other disk."""
import json, collections, sys
R = [json.loads(l) for l in open(sys.argv[1])]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
print("to_end distribution of last releases by status:")
for st in ("success", "fail", "ongoing", "timeout"):
    xs = sorted(r["to_end"] for r in R if r["last"] and r["status"] == st)
    if xs: print(" ", st, len(xs), xs[:15], "...", xs[-5:])
print("statuses:", collections.Counter(r["status"] for r in R))
def outcome(r):
    if r["last"] and r["to_end"] <= K:
        return "end_" + r["status"]
    return "continued"
for r in R: r["out"] = outcome(r)
print("\n-- vs offset to TARGET disk (cm bins) --")
b = collections.defaultdict(collections.Counter)
for r in R: b[int(r["d_target"] * 100)][r["out"]] += 1
for k in sorted(b): print(f"  {k:3d}-{k+1:3d} cm", dict(b[k]))
print("\n-- vs offset to nearest OTHER disk (cm bins), releases with d_target > 0.06 --")
b = collections.defaultdict(collections.Counter)
for r in R:
    if r["d_target"] > 0.06: b[int(r["d_wrong"] * 100)][r["out"]] += 1
for k in sorted(b): print(f"  {k:3d}-{k+1:3d} cm", dict(b[k]))
s = [r["d_target"] for r in R if r["out"] == "end_success"]
c = [r for r in R if r["out"] == "continued"]
f = [r for r in R if r["out"] == "end_fail"]
print("\nmax d_target among releases ending in success:", max(s))
print("continued releases sorted by d_target (first 12):", [(r["d_target"], r["d_wrong"], r["z"]) for r in sorted(c, key=lambda r: r["d_target"])[:12]])
print("fail-ending releases (d_target, d_wrong, z):", sorted((r["d_target"], r["d_wrong"], r["z"]) for r in f))
print("continued releases sorted by d_wrong (first 12):", sorted((r["d_wrong"], r["d_target"], r["z"]) for r in c)[:12])
