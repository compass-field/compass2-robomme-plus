"""Harvest gripper releases of a carried cube from existing VideoPlaceButton rollouts (original RoboMME).

For every episode record with a step trace: a release is a step where the gripper command switches to open
after at least 5 steps of holding (opening 0.010-0.033 with the gripper commanded closed). Logged per
release: TCP xy offset to the compiled target disk (our tracker estimate), to the nearest other disk, TCP z,
steps from the release to the episode end, and the final status. Uses only our own records and compiled
decisions; nothing of the simulator state.
"""
import glob, json, sys, math
from pathlib import Path
RES = Path("${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass_field/resets/VideoPlaceButton")
out = []
for f in sorted(glob.glob("${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/**/*videoplacebutton*/ep*_*.json", recursive=True)):
    if "/resets/" in f or "compass2" in f:
        continue
    r = json.load(open(f))
    tr = r.get("trace")
    if not tr:
        continue
    ep = r["episode"]
    c = r.get("compiled") or json.load(open(RES / f"ep{ep}" / "compiled.json"))
    disk, wrong = c["place_xy"], c["other_disk_xy"]
    P, F, C = tr["p"], tr["finger"], tr["cmd"]
    n = len(P) - 1
    hold = 0
    rels = []
    for i in range(1, n + 1):
        holding = C[i] < 0 and 0.010 < F[i] < 0.033
        if C[i] > 0 and C[i - 1] < 0 and hold >= 5:
            rels.append(i)
        hold = hold + 1 if holding else 0
    for k, i in enumerate(rels):
        x, y, z = P[i]
        d = math.dist((x, y), disk)
        w = min((math.dist((x, y), q) for q in wrong), default=9)
        out.append({"run": f.split("/robomme/")[1].rsplit("/", 1)[0], "ep": ep, "mode": r["mode"], "k": k,
                    "n_rel": len(rels), "step": i, "d_target": round(d, 4), "d_wrong": round(w, 4), "z": round(z, 3),
                    "to_end": n - i, "status": r["status"], "last": k == len(rels) - 1})
Path(sys.argv[1]).write_text("\n".join(map(json.dumps, out)) + "\n")
print(len(out), "releases")
