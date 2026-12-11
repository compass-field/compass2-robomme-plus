import sys, time
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

def merge_objs(objs_f, objs_w, merge_dist=0.045):
    # Prefer whichever view gives larger area when within merge_dist, or wrist on tie
    merged = []
    for cam, lst in [("wrist", objs_w), ("front", objs_f)]:
        for o in lst:
            near = [u for u in merged if np.linalg.norm(np.asarray(u.xy) - np.asarray(o.xy)) < merge_dist]
            if near:
                if o.area > near[0].area * 1.15:
                    merged[merged.index(near[0])] = o
                continue
            merged.append(o)
    return merged

def analyze_frames(vid_frames, exec0_frame_f, exec0_frame_w=None, stride=2):
    t0 = time.time()
    # 1. Detect final containers at exec0
    sc_ef = pg.detect(exec0_frame_f, drop=("tall", "fragment"))
    sc_ew = pg.detect(exec0_frame_w, drop=("tall", "fragment")) if exec0_frame_w is not None else None
    raw_bins = merge_objs(
        [o for o in sc_ef.objects if 0.050 <= o.top <= 0.115 and o.area * 1e4 >= 6.0],
        [o for o in sc_ew.objects if 0.050 <= o.top <= 0.115 and o.area * 1e4 >= 6.0] if sc_ew else [],
        merge_dist=0.045,
    )
    large_areas = [o.area * 1e4 for o in raw_bins if o.area * 1e4 >= 15.0]
    area_med = float(np.median(large_areas)) if large_areas else 32.0
    bins = [o for o in raw_bins if o.area * 1e4 >= max(10.0, 0.30 * area_med)]
    bins.sort(key=lambda o: (round(o.xy[0], 2), round(o.xy[1], 2)))

    # 2. Sample video frames
    nv = len(vid_frames)
    idxs = sorted(set(list(range(0, nv, stride)) + [max(0, nv - 1)]))
    clusters = []
    for t in idxs:
        fr_f, fr_w = vid_frames[t]
        sc_f = pg.detect(fr_f, drop=("tall", "fragment"))
        sc_w = pg.detect(fr_w, drop=("tall", "fragment")) if fr_w is not None else None
        cubes_t = merge_objs(
            [o for o in sc_f.objects if 0.015 <= o.top <= 0.050 and o.area * 1e4 >= 4.0],
            [o for o in sc_w.objects if 0.015 <= o.top <= 0.050 and o.area * 1e4 >= 4.0] if sc_w else [],
            merge_dist=0.030,
        )
        for o in cubes_t:
            m = [c for c in clusters if np.linalg.norm(c["xy"] - np.asarray(o.xy)) < 0.035]
            obs_item = (t, o.colour["name"], float(o.colour.get("s", 0.0)), float(o.area * 1e4), o.colour["rgb"])
            if not m:
                clusters.append({"xy": np.array(o.xy, dtype=float), "obs": [obs_item]})
            else:
                m[0]["obs"].append(obs_item)
                # update running xy median/mean
                m[0]["xy"] = 0.8 * m[0]["xy"] + 0.2 * np.array(o.xy, dtype=float)

    # 3. Bind each valid cube cluster to its covering exec0 container
    bound = {}  # bin_idx -> dict
    for c in clusters:
        ts = [x[0] for x in c["obs"]]
        max_ar = max(x[3] for x in c["obs"])
        if max_ar < 5.0:
            continue
        if max(ts) >= nv - 2 and len(ts) > 2:
            # still uncovered at end of video (unless never covered) -> skip unless covered at exec0
            pass
        # Find nearest exec0 bin within 0.055m
        if not bins:
            continue
        dists = [float(np.linalg.norm(c["xy"] - np.asarray(b.xy))) for b in bins]
        bi = int(np.argmin(dists))
        if dists[bi] > 0.055:
            continue
        # Vote color
        scores = {}
        for _, cname, sat, ar, _ in c["obs"]:
            w = ar * (0.2 if cname in ("white", "grey", "black") else (1.0 + sat))
            scores[cname] = scores.get(cname, 0.0) + w
        best_col = max(scores, key=scores.get)
        total_w = sum(scores.values())
        conf = scores[best_col] / max(total_w, 1e-6)
        entry = {"bin_idx": bi, "bin_xy": np.asarray(bins[bi].xy), "cube_xy": c["xy"],
                 "dist": dists[bi], "colour": best_col, "conf": conf, "n_obs": len(c["obs"]),
                 "t_range": (min(ts), max(ts)), "scores": scores}
        if bi not in bound or entry["n_obs"] > bound[bi]["n_obs"]:
            bound[bi] = entry
    dt = time.time() - t0
    return bins, bound, dt

f = h5py.File("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmask.h5", "r")
for ep_name in sorted(f.keys()):
    ep = f[ep_name]
    tks = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    nv = sum(bool(ep[tk]["info/is_video_demo"][()]) for tk in tks)
    goal = ep["setup/task_goal"][()][0]
    if isinstance(goal, bytes): goal = goal.decode()
    vid = [(pg.frame_from_h5(ep[f"timestep_{t}"], "front", step=t),
            pg.frame_from_h5(ep[f"timestep_{t}"], "wrist", step=t)) for t in range(nv)]
    ef = pg.frame_from_h5(ep[f"timestep_{nv}"], "front", step=nv)
    ew = pg.frame_from_h5(ep[f"timestep_{nv}"], "wrist", step=nv)
    bins, bound, dt = analyze_frames(vid, ef, ew, stride=2)
    print(f"=== {ep_name} ({dt:.1f}s) goal={goal!r} ===")
    print(f"  bins={len(bins)}, bound_cubes={len(bound)}")
    for bi, e in sorted(bound.items()):
        print(f"    bin#{bi} xy=({e['bin_xy'][0]:.3f},{e['bin_xy'][1]:.3f}) <- {e['colour']:6s} (conf={e['conf']:.2f}, n={e['n_obs']}, t={e['t_range']}, d={e['dist']:.3f})")
