import json, glob, numpy as np
for f in sorted(glob.glob("${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass_field/resets/VideoPlaceButton/ep*/vpb_tracks.json")):
    r = json.load(open(f))
    if r["swap_window"]:
        print(f.split("/")[-2], r["swap_window"], [t["frames_vacated"] for t in r["tracks"]], r["consistent"])
d = np.load("${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass_field/resets/VideoPlaceButton/ep0/demo.npz")
print({k: d[k].shape for k in d.files})
print(json.load(open("${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass_field/resets/VideoPlaceButton/ep0/meta.json")).keys())
