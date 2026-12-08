#!/usr/bin/env python3
"""Real look-and-answer calls on Plus demo key frames (answer_sheet + plus_geo), scored against the expert's own
picks in the demo execution (the container / object nearest the expert's TCP when its gripper closed). No simulator
state is read.

Questions:
  VideoUnmask / VideoUnmaskSwap: "Which numbered container hides the <colour> cube?" for each single-container step
    of the instruction before the first "all containers" step (the k-th expert grasp answers step k).
    Keys: the last front frame before the cubes are covered (plus_geo colour-object count drops), and for the swap
    task 3 frames spread over the swapping plus the last video frame.
  VideoRepick: "Which numbered object was picked up in the video?" Keys: shortly before the video grasp, at it, and
    after the object was put down again. When the target is hidden from the front camera, the wrist view is asked.
Current frame: the first execution frame (front); candidates: every plus_geo object (the button included).

Usage: sheet_trial.py --out DIR [--max-calls 30] [--dry]  (env COMPASS_LLM_BROKER)
"""
import argparse, glob, json, os, re, sys, time
from pathlib import Path
import numpy as np
import h5py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg
from tasks import answer_sheet as asr

COLOURS = "red|green|blue|yellow|purple|orange|white|black|grey|gray|pink|cyan|magenta"


def h5(task):
    demos_glob = os.environ.get("ROBOMME_PLUS_DEMOS_GLOB", f"./demos/*/h5/record_dataset_{task}.h5"); return h5py.File(glob.glob(demos_glob.format(task=task) if "{task}" in demos_glob else demos_glob)[0], "r")


def frames_of(e):
    n = len([k for k in e.keys() if k.startswith("timestep")])
    nv = sum(bool(e[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
    return n, nv


def single_steps(goal):
    """Colours of the single-container steps before the first 'all' step."""
    out = []
    for part in re.split(r",|followed by|and finally|then", goal):
        m = re.search(rf"(all containers|the container|the one) hiding (?:the )?({COLOURS}) cube", part)
        if not m:
            continue
        if m.group(1).startswith("all"):
            break
        out.append(m.group(2))
    return out


def expert_grasps(e, nv, n):
    w = [float(e[f"timestep_{t}/obs/gripper_state"][()][0]) for t in range(nv, n)]
    ev = [t + nv for t, k in asr.gripper_events(w) if k == "grasp"]
    return [(t, np.asarray(e[f"timestep_{t}/obs/eef_state"][()][:2], float)) for t in ev]


def track_labels(e, nv, grasps, cands, cam="front", lead=8, max_d=0.035):
    """Label of each expert grasp in the candidate numbering of the first execution frame: candidates are tracked
    (plus_geo.GeoTracker) from the first execution frame to `lead` frames before each grasp, and the grasp takes the
    track nearest the expert's TCP. Containers that keep moving during execution are followed this way."""
    if not grasps:
        return []
    tr = pg.GeoTracker(gate=0.03, gate_max=0.08)
    tr.observe(pg.Scene([c for c in cands], [], (0, 0, 0), 1.0, [], cam, nv))
    t2c = {tid: c.id for tid, c in zip(sorted(tr.tracks), cands)}
    out, gi = [], 0
    for t in range(nv + 1, grasps[-1][0] - lead + 1):
        while gi < len(grasps) and t == grasps[gi][0] - lead:
            xy = grasps[gi][1]
            near = [(float(np.linalg.norm(tr.tracks[i]["xy"] - xy)), i) for i in t2c if tr.tracks[i]["miss"] < 10]
            d, i = min(near) if near else (1.0, None)
            out.append(t2c[i] if d < max_d else None)
            gi += 1
        if gi >= len(grasps):
            break
        tr.observe(pg.detect(pg.frame_from_h5(e[f"timestep_{t}"], cam, t)))
    while len(out) < len(grasps):
        out.append(None)
    return out


def label_for(cands, xy, max_d=0.035):
    d = [(float(np.linalg.norm(np.asarray(c.xy) - xy)), c.id) for c in cands]
    if not d:
        return None
    dist, i = min(d)
    return i if dist < max_d else None


def rgb(e, t):
    return np.asarray(e[f"timestep_{t}/obs/front_rgb"][()])


def cover_frames(e, nv, stride=3, max_keys=3):
    """Key frames before each covering: the frames just before the number of coloured (chromatic) objects drops
    (asr.last_before_drop on the plus_geo count), the first of them being the last frame with every cube visible."""
    ts = list(range(0, nv, stride))
    cnt = []
    for t in ts:
        sc = pg.detect(pg.frame_from_h5(e[f"timestep_{t}"], "front", t))
        cnt.append(sum(1 for o in sc.objects if not o.colour["achromatic"]))
    drops = asr.last_before_drop(cnt, drop=1, hold=2)
    keys = asr.pick_key_frames(len(ts), [(i, "before a cube was covered") for i in drops], max_frames=max_keys,
                               min_gap=1)
    return [ts[i] for i, _ in keys], cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-calls", type=int, default=30)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--tasks", default="VideoUnmask,VideoUnmaskSwap,VideoRepick")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sheet = asr.AnswerSheet(max_calls=a.max_calls, max_seconds=3600, timeout=150, retries=1,
                            cache_dir=out / "calls", log=print)
    results = []
    for task in a.tasks.split(","):
        f = h5(task)
        for ep in sorted(f.keys()):
            e = f[ep]
            n, nv = frames_of(e)
            goal = e["setup/task_goal"][()][0].decode()
            cur = rgb(e, nv)
            sc = pg.detect(pg.frame_from_h5(e[f"timestep_{nv}"], "front", nv))
            cands = [o for o in sc.objects if o.kind == "object"]
            grasps = expert_grasps(e, nv, n)
            qs = []
            if task in ("VideoUnmask", "VideoUnmaskSwap"):
                tcs, cnt = cover_frames(e, nv)
                keys = [(f"video before covering {i + 1} (frame {t})", rgb(e, t)) for i, t in enumerate(tcs)]
                tc = tcs[-1] if tcs else None
                if task == "VideoUnmaskSwap" and tc is not None:
                    keys = keys[:2]
                    for t in np.linspace(tc + 10, nv - 1, 4).astype(int)[:2]:
                        keys.append((f"while the containers move (video frame {t})", rgb(e, t)))
                    keys.append(("last video frame", rgb(e, nv - 1)))
                steps = single_steps(goal)
                labs = track_labels(e, nv, grasps[:len(steps)], cands) if steps else []
                for k, col in enumerate(steps):
                    lab = labs[k] if k < len(labs) else None
                    if lab is None and k < len(grasps):
                        lab = label_for(cands, grasps[k][1])      # containers that did not move: direct
                    q = (f"In the video, cubes were shown and then covered by identical containers"
                         f"{' that then moved around' if task == 'VideoUnmaskSwap' else ''}. "
                         f"Which numbered container (current frame) hides the {col} cube?")
                    nb = len(keys) if task == "VideoUnmask" else 1
                    qs.append((q, keys, lab, f"{col} (step {k + 1})", 1, dict(blends=nb, crops=nb)))
            else:
                wv = [float(e[f"timestep_{t}/obs/gripper_state"][()][0]) for t in range(nv)]
                ev = asr.gripper_events(wv)
                gv = [t for t, k in ev if k == "grasp"]
                keys = []
                if gv:
                    rv = [t for t, k in ev if k == "release" and t > gv[0]]
                    keys = [("video, shortly before the grasp", rgb(e, max(0, gv[0] - 8))),
                            ("video, the gripper closes on the object", rgb(e, gv[0]))]
                    if rv:
                        # the picked object is put down again: where it is now
                        keys.append(("video, after the object was put down again", rgb(e, min(nv - 1, rv[0] + 25))))
                lab = label_for(cands, grasps[0][1]) if grasps else None
                q = ("In the video the robot picked up one object and put it down again. Which numbered object in the "
                     "current frame is that same object (look where it was put down)?")
                if lab is None and grasps:
                    # the target is hidden from the front camera (pillar): ask on the wrist view (not aligned with
                    # the video, so no blend and no boxes on the key frames)
                    wsc = pg.detect(pg.frame_from_h5(e[f"timestep_{nv}"], "wrist", nv))
                    wc = [o for o in wsc.objects if o.kind == "object"]
                    # wrist candidates: the label is the one under the expert's first grasp
                    wl = label_for(wc, grasps[0][1])
                    qs.append((q + " (The current frame is from the wrist camera, looking down at the table from above "
                               "the robot base side; the video is from the fixed front camera.)", keys, wl,
                               "picked object (wrist)", 1, dict(current=np.asarray(e[f"timestep_{nv}/obs/wrist_rgb"][()]),
                                                                 cands=wc, mark_keys=False, blends=0)))
                else:
                    qs.append((q, keys, lab, "picked object", 1))
            for item in qs:
                q, keys, lab, what, na = item[:5]
                kw = dict(item[5]) if len(item) > 5 else {}
                cc = kw.pop("cands", cands)
                cu = kw.pop("current", cur)
                bk = dict(blends=1, crops=1)
                bk.update(kw)
                rec = dict(task=task, ep=ep, what=what, label=lab, n_cands=len(cc), n_keys=len(keys))
                if a.dry:
                    text, imgs = sheet.build(q, cc, cu, keys, n_answers=na, **bk)
                    for nm, im in imgs:
                        im.save(out / f"{task}_{ep}_{what.split()[0]}_{nm}")
                    rec.update(dry=True, images=len(imgs))
                else:
                    ans = sheet.ask(q, cc, cu, keys=keys, n_answers=na, tag=f"{task}.{ep}.{what.split()[0]}", **bk)
                    rec.update(ok=ans.ok, ids=ans.ids, conf=ans.confidence, reason=ans.reason[:200],
                               latency=round(ans.latency, 1), usage=ans.usage, cached=ans.cached,
                               correct=(ans.ok and lab is not None and ans.ids == [lab]))
                results.append(rec)
                print(json.dumps({k: v for k, v in rec.items() if k != "usage"}), flush=True)
    scored = [r for r in results if r.get("label") is not None and "ok" in r]
    summ = dict(questions=len(results), scored=len(scored), correct=sum(bool(r["correct"]) for r in scored),
                answered=sum(bool(r.get("ok")) for r in results), stats=sheet.stats(),
                latency_median=float(np.median([r["latency"] for r in results if "latency" in r])) if results and not a.dry else None)
    json.dump(dict(summary=summ, results=results), open(out / "sheet_trial.json", "w"), indent=1, default=str)
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    main()
