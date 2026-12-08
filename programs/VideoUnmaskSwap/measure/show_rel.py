import json, collections, sys
R = [json.loads(l) for l in open(sys.argv[1])]
print(collections.Counter(r["run"] for r in R))
for r in sorted(R, key=lambda r: r["d_target"]):
    print("%-45s ep%-3d %-9s k%d/%d dT=%.3f dW=%.3f z=%.3f to_end=%4d %s" % (
        r["run"][:45], r["ep"], r["mode"], r["k"], r["n_rel"], r["d_target"], r["d_wrong"], r["z"], r["to_end"], r["status"]))
