#!/usr/bin/env python3
"""Release probe on the original RoboMME VideoPlaceOrder (measurement only, not part of the skill).

Same method as probe_release.py (VideoPlaceButton), on the VideoPlaceOrder Plus field: it re-measures for
VideoPlaceOrder the release radius (DROP_RADIUS) and the wrong-disk bump (DISK_BUMP_HALF) that the field
inherits from the VideoPlaceButton measurements. Decisions and region tables come from runs of the Plus pipeline
on the original simulator (<runs>/ep<i>/dump/ep0/{compiled,regions}.json).

Runs the cleaned task field with the placement goal shifted by a known xy offset from our estimate of a disk
centre (the target disk, or one of the other disks), lets the field's place timeout release the cube there, and
records the TCP offset at the release and the episode status shortly after it. The status is the benchmark's
own episode outcome; disk positions are our tracker estimates (compiled.json). No simulator state is read.

Usage (cwd = package root sim/robomme):
  probe_release_vpo.py <runs dir> <out jsonl> <ref target|wrong> <episodes e.g. 0-5> <offsets e.g. 0.04,0.05>
"""
import json, math, os, sys, traceback
import numpy as np
sys.path.insert(0, os.getcwd())
if os.environ.get("ROBOMME_POLICY_REPO"):
    sys.path.insert(0, os.path.join(os.environ["ROBOMME_POLICY_REPO"], "examples", "robomme"))
from openpi_client import websocket_client_policy as wcp  # noqa: E402
import runtime  # noqa: E402
import tasks.videoplacebutton as V  # noqa: E402
from tasks.videoplaceorder_plus import VideoPlaceOrderPlusField  # noqa: E402

AFTER = 40           # steps watched after the first release
V.DWELL_MAX = 24     # shorter place timeout for the probe
V.DROP_RADIUS = 9.0  # probe only: every release goes to the retreat stage (no re-pick loop)


class StopProbe(Exception):
    pass


def best_dir(p, avoid):
    """Unit xy direction (of 16) that keeps p + 0.08 dir farthest from every point in `avoid`."""
    dirs = [np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    return max(dirs, key=lambda d: min((np.linalg.norm(p + 0.08 * d - q) for q in avoid), default=9))


class Probe(VideoPlaceOrderPlusField):
    def __init__(self, compiled, regions, instruction, ref, offset, **kw):
        super().__init__(compiled, regions, instruction, place_radius=0.012, premise_check=False, **kw)
        self.true_disk = self.disk.copy()
        self.true_wrong = [w.copy() for w in self.wrong]
        obstacles = [o[:2] for o in self.others] + ([self.button[:2]] if self.button is not None else [])
        if ref == "target":
            base = self.true_disk[:2]
            avoid = [w[:2] for w in self.true_wrong] + obstacles
        else:   # the other disk nearest the robot base (x closest to 0); its bump is removed
            k = min(range(len(self.wrong)), key=lambda i: abs(self.wrong[i][0]))
            base = self.true_wrong[k][:2]
            avoid = [self.true_disk[:2]] + [w[:2] for i, w in enumerate(self.true_wrong) if i != k] + obstacles
            self.wrong = [w for i, w in enumerate(self.wrong) if i != k]
        d = best_dir(base, avoid)
        self.disk = np.array([*(base + offset * d), self.true_disk[2]])
        self.ref, self.offset, self.first_release = ref, offset, None
        self._rp, self._hold, self._prev_cmd = None, 0, 1.0
        self._stage = self._build()

    def update(self, o):
        # release = the gripper command switches to open in the place stage after >= 5 holding steps
        if self.first_release is None and self.name == "place" and o.cmd_gripper > 0 and self._prev_cmd < 0 \
                and self._hold >= 5:
            self.first_release, self._rp = o.step, [round(float(x), 4) for x in o.p]
        self._hold = self._hold + 1 if (o.cmd_gripper < 0 and V.HOLD_MIN < o.finger < V.HOLD_MAX) else 0
        self._prev_cmd = o.cmd_gripper
        ev = super().update(o)
        if self.first_release is not None and o.step >= self.first_release + AFTER:
            raise StopProbe()
        return ev


def main():
    resets, out, ref, eps, offs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    a, _, b = eps.partition("-")
    eps = range(int(a), int(b or a) + 1)
    offs = [float(x) for x in offs.split(",")]
    builder = runtime.make_builder("VideoPlaceOrder", max_steps=500)
    client = wcp.MMEVLAWebsocketClientPolicy("127.0.0.1", 8001)
    for e in eps:
        d = f"{resets}/ep{e}/dump/ep0"
        compiled, regions = json.load(open(f"{d}/compiled.json")), json.load(open(f"{d}/regions.json"))
        for off in offs:
            rec = {"ep": e, "ref": ref, "offset": off}
            ep = None
            try:
                ep = runtime.Episode(builder, e, client, video=False)
                task = Probe(compiled, regions, ep.instruction, ref, off)
                rec["goal_xy"] = np.round(task.disk[:2], 4).tolist()
                try:
                    res = runtime.run_episode(ep, task, mode="field")
                    tr = res["trace"]
                except StopProbe:
                    pass
                rec["status"], rec["steps"] = ep.status, ep.steps
                rec["release_step"], rec["release_p"] = task.first_release, task._rp
                rec["by"] = task.releases[0]["by"] if task.releases else None
                if task._rp is not None:
                    xy = np.array(task._rp[:2])
                    rec["d_target"] = round(float(np.linalg.norm(xy - task.true_disk[:2])), 4)
                    rec["d_wrong"] = round(min((float(np.linalg.norm(xy - w[:2])) for w in task.true_wrong), default=9.0), 4)
                rec["ledger"] = task.ledger()
            except Exception as exc:
                rec.update(status="error", error=repr(exc), tb=traceback.format_exc()[-800:])
            finally:
                if ep is not None:
                    ep.close()
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec.get(k) for k in ("ep", "ref", "offset", "status", "steps", "release_step", "by", "d_target", "d_wrong")}), flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
