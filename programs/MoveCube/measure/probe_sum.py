import json, glob, collections
R = [json.loads(l) for f in sorted(glob.glob("${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass2/probe/[tw]*.jsonl")) for l in open(f)]
print(len(R), "probe episodes;", collections.Counter(r["status"] for r in R))
for ref, key in (("target", "d_target"), ("wrong", "d_wrong")):
    rs = sorted((r for r in R if r["ref"] == ref and r.get(key) is not None), key=lambda r: r[key])
    print(f"-- {ref}: release offset to that disk -> status (steps after release)")
    for r in rs:
        print(f"  ep{r['ep']:<2} cmd {r['offset']:.3f}  {key} {r[key]:.4f}  other {r['d_wrong' if ref == 'target' else 'd_target']:.3f}  z {r['release_p'][2]:.3f}  {r['status']:8s} +{r['steps'] - r['release_step']}")
    nr = [r for r in R if r["ref"] == ref and r.get(key) is None]
    if nr: print("  no release:", [(r["ep"], r["offset"], r["status"], r.get("error", "")[:60]) for r in nr])
