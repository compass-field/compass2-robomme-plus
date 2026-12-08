"""Distances of the named cube's demonstration rests to the nearest disk track (our tracker output, 50 layouts)."""
import json, glob, collections
D = []
for f in sorted(glob.glob("${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass_field/resets/VideoPlaceButton/ep*/vpb_tracks.json")):
    r = json.load(open(f))
    ep = int(f.split("/ep")[1].split("/")[0])
    ds = [x["disk_distance_m"] for x in r["cube_rests"]]
    D.append((ep, ds, r["n_disks"], r["swap_window"] is not None, len(r["swap_pair_tracks"]),
              [t["displacement_m"] for t in r["tracks"]]))
allds = sorted(d for _, ds, *_ in D for d in ds if d is not None)
print("n rests", len(allds))
print("sorted distances:", allds)
print("per-episode rest count:", collections.Counter(len(ds) for _, ds, *_ in D))
print("rest patterns (rounded):", [(e, [round(d, 3) for d in ds]) for e, ds, *_ in D][:50])
print("disks per layout:", collections.Counter(n for _, _, n, *_ in D))
print("moving disks (displacement > 3 cm) per layout with a swap window:",
      collections.Counter(sum(x > 0.03 for x in disp) for _, _, _, sw, _, disp in D if sw))
print("layouts with swap window:", sum(sw for *_, sw, _, _ in [(a, b, c, d, e, f) for a, b, c, d, e, f in D]))
