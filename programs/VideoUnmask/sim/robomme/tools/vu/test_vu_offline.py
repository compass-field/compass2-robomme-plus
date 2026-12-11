import sys
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry
from tasks import plus_geo as pg
from tasks import vu_plus as vp

# 1. Unit tests for parse_instruction
cases = [
    ("Watch the video carefully, then pick up the container hiding the blue cube, followed by the one hiding the red cube, and finally the one hiding the green cube.",
     [("blue", "one"), ("red", "one"), ("green", "one")]),
    ("Watch the video carefully, then pick up the container hiding the green cube, followed by all containers hiding blue cubes, and finally all containers hiding red cubes.",
     [("green", "one"), ("blue", "all"), ("red", "all")]),
    ("Watch the video carefully, then pick up all containers hiding green cubes, followed by all containers hiding blue cubes, and finally the one hiding the red cube.",
     [("green", "all"), ("blue", "all"), ("red", "one")]),
    ("watch the video carefully, then pick up the container hiding the green cube, finally pick up another container hiding the red cube",
     [("green", "one"), ("red", "one")]),
    ("watch the video carefully, then pick up two containers hiding violet cubes",
     [("violet", "count")]),
]
for instr, expected in cases:
    reqs, unc = vp.parse_instruction(instr)
    got = [(r["colour"], r["mode"]) for r in reqs]
    assert not unc and got == expected, f"parse mismatch: {got} != {expected}"
print("PASS parse_instruction unit tests (5/5)")

# 2. Offline dry-run of analyze_scene + _resolve_plan on the 3 Plus H5 demos
H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmask.h5")
f = h5py.File(H5_PATH, "r")

class MockSim:
    def __init__(self, ep, nv):
        self.ep, self.nv = ep, nv
    def frames(self, start=0, count=64):
        out = []
        for k in range(start, min(self.nv, start + count)):
            g = self.ep[f"timestep_{k}"]
            out.append({
                "obs": {
                    "front_rgb": g["obs/front_rgb"][()],
                    "front_depth": g["obs/front_depth"][()],
                    "front_camera_extrinsic": g["obs/front_camera_extrinsic"][()],
                    "wrist_rgb": g["obs/wrist_rgb"][()],
                    "wrist_depth": g["obs/wrist_depth"][()],
                    "wrist_camera_extrinsic": g["obs/wrist_camera_extrinsic"][()],
                    "joint_state": g["obs/joint_state"][()],
                    "eef_state": g["obs/eef_state"][()],
                    "gripper_state": g["obs/gripper_state"][()],
                },
                "frame_index": k,
            })
        return {"frames": out}

for ep_name in sorted(f.keys()):
    ep = f[ep_name]
    tks = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    nv = sum(bool(ep[tk]["info/is_video_demo"][()]) for tk in tks)
    goal = ep["setup/task_goal"][()][0]
    if isinstance(goal, bytes):
        goal = goal.decode()
    g0 = ep[f"timestep_{nv}"]
    fr_ef = pg.frame_from_h5(g0, "front", step=0)
    fr_ew = pg.frame_from_h5(g0, "wrist", step=0)
    obs0 = SimpleNamespace(
        rgb=fr_ef.rgb, depth=fr_ef.depth, extrinsic=fr_ef.extrinsic,
        wrist=fr_ew.rgb, wrist_depth=fr_ew.depth, wrist_extrinsic=fr_ew.extrinsic, wrist_K=fr_ew.K,
        q=fr_ef.q, p=fr_ef.eef[:3], finger=fr_ef.finger,
    )
    ctx = SimpleNamespace(
        instruction=goal,
        episode=SimpleNamespace(obs=obs0, sim=MockSim(ep, nv)),
        video_len=nv,
        dump=Path("<DEV_RUNS_DIR>"),
        skill=None,
        log=print,
        calls=[],
    )
    reqs, p_unc = vp.parse_instruction(goal)
    info = vp.analyze_scene(ctx, ctx.log)
    plan, reasons = vp._resolve_plan(ctx, info, reqs, p_unc)

    # Compare planned target sequence against expert pick end_xy in H5
    subs = [ep[tk]["info/simple_subgoal"][()].decode() if isinstance(ep[tk]["info/simple_subgoal"][()], bytes) else str(ep[tk]["info/simple_subgoal"][()]) for tk in tks[nv:]]
    eefs = np.array([ep[tk]["obs/eef_state"][()] for tk in tks[nv:]], dtype=float)
    expert_picks = []
    for i in range(len(subs)):
        if "pick up" in subs[i] and (i == len(subs) - 1 or subs[i + 1] != subs[i]):
            expert_picks.append(eefs[i, :2])
    planned_xys = [info["bins"][p["bin_idx"]].xy for p in plan]
    assert len(planned_xys) == len(expert_picks), f"{ep_name}: count {len(planned_xys)} != {len(expert_picks)}"
    # Within each colour group ("all"), order can be any permutation; check set match per colour group!
    idx = 0
    for r in reqs:
        if r["mode"] == "one":
            d = float(np.linalg.norm(np.asarray(planned_xys[idx]) - expert_picks[idx]))
            assert d < 0.03, f"{ep_name} idx={idx} dist={d}"
            idx += 1
        else:
            k = len([p for p in plan[idx:] if p["colour"] == r["colour"]]) if r["mode"] == "all" else r["count"]
            exp_group = expert_picks[idx:idx + k]
            got_group = planned_xys[idx:idx + k]
            for gx in got_group:
                assert min(float(np.linalg.norm(np.asarray(gx) - ex)) for ex in exp_group) < 0.03, f"{ep_name} group mismatch"
            idx += k
    assert not reasons, f"{ep_name} unexpected uncertainty: {reasons}"
    print(f"PASS {ep_name}: {len(plan)}/{len(expert_picks)} targets matched expert within 3 cm, reasons={reasons}")
