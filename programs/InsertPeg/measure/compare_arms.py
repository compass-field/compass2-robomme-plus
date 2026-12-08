"""Side-by-side success of the Compass1 (c1) and cleaned (c2) VideoPlaceButton arms, plus decision differences."""
import json, os
ROOT = "${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass2"
def recs(a):
    p = f"{ROOT}/vpb_{a}/runs.jsonl"
    out = {}
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r["episode"] not in out or out[r["episode"]] == "error":
                out[r["episode"]] = r["status"]
    return out
c1, c2 = recs("c1"), recs("c2")
for name, eps in (("dev 0-11", range(0, 12)), ("held-out 12-49", range(12, 50))):
    s1 = sum(c1.get(e) == "success" for e in eps); n1 = sum(e in c1 for e in eps)
    s2 = sum(c2.get(e) == "success" for e in eps); n2 = sum(e in c2 for e in eps)
    print(f"{name}: c1 {s1}/{n1}  c2 {s2}/{n2}")
print("c1 non-success:", {e: s for e, s in c1.items() if s != "success"})
print("c2 non-success:", {e: s for e, s in c2.items() if s != "success"})
dd = []
for e in range(50):
    a, b = f"{ROOT}/resets_c1/VideoPlaceButton/ep{e}/compiled.json", f"{ROOT}/resets/VideoPlaceButton/ep{e}/compiled.json"
    if os.path.exists(a) and os.path.exists(b):
        x, y = json.load(open(a)), json.load(open(b))
        if x["place_target"] != y["place_target"] or x["target_cube"] != y["target_cube"]:
            dd.append(e)
    else:
        dd.append((e, "missing"))
print("episodes whose place_target/target_cube differ c1 vs c2:", dd)
