import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmask.h5")
OUT_DIR = Path("<DEV_RUNS_DIR>")

f = h5py.File(H5_PATH, "r")

for ep_name in sorted(f.keys()):
    ep = f[ep_name]
    tks = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    nv = sum(bool(ep[tk]["info/is_video_demo"][()]) for tk in tks)
    print(f"\n==================== {ep_name} (nv={nv}) ====================")
    eef_v = np.array([ep[tk]["obs/eef_state"][()] for tk in tks[:nv]], dtype=float)
    print(f"  video eef range: x=[{eef_v[:,0].min():.3f},{eef_v[:,0].max():.3f}] y=[{eef_v[:,1].min():.3f},{eef_v[:,1].max():.3f}] z=[{eef_v[:,2].min():.3f},{eef_v[:,2].max():.3f}]")
    eef_e0 = ep[tks[nv]]["obs/eef_state"][()]
    print(f"  exec0 eef: {np.round(eef_e0[:3], 3)}")

    cube_clusters = []
    bin_clusters = []
    for t in range(0, nv, 2):
        g = ep[f"timestep_{t}"]
        fr_f = pg.frame_from_h5(g, "front", step=t)
        fr_w = pg.frame_from_h5(g, "wrist", step=t)
        for cam, fr in [("front", fr_f), ("wrist", fr_w)]:
            sc = pg.detect(fr, drop=("tall", "fragment"))
            for o in sc.objects:
                if 0.015 <= o.top <= 0.050:
                    m = [c for c in cube_clusters if np.linalg.norm(c["xy"] - o.xy) < 0.03]
                    item = (t, cam, o.colour["name"], round(o.top,3), round(o.area*1e4,1), o.colour["rgb"])
                    if not m:
                        cube_clusters.append({"xy": np.array(o.xy), "obs": [item]})
                    else:
                        m[0]["obs"].append(item)
                elif 0.055 <= o.top <= 0.110 and o.area * 1e4 >= 10.0:
                    m = [b for b in bin_clusters if np.linalg.norm(b["xy"] - o.xy) < 0.04]
                    if not m:
                        bin_clusters.append({"xy": np.array(o.xy), "first_t": t, "last_t": t, "max_area": o.area*1e4})
                    else:
                        m[0]["last_t"] = t
                        m[0]["max_area"] = max(m[0]["max_area"], o.area*1e4)

    print(f"  Cube clusters found ({len(cube_clusters)}):")
    for i, c in enumerate(cube_clusters):
        ts = [x[0] for x in c["obs"]]
        cols = {}
        for _, cam, cn, _, ar, rgb in c["obs"]:
            cols[cn] = cols.get(cn, 0) + 1
        sample_rgb = c["obs"][0][5]
        cams = sorted(set(x[1] for x in c["obs"]))
        cx, cy = c["xy"]
        print(f"    cube#{i}: xy=({cx:.3f},{cy:.3f}) t=[{min(ts)}..{max(ts)}] cams={cams} cols={cols} sample_rgb={sample_rgb}")
    print(f"  Bin clusters in video ({len(bin_clusters)}):")
    for i, b in enumerate(bin_clusters):
        bx, by = b["xy"]
        ft, lt, ma = b["first_t"], b["last_t"], b["max_area"]
        print(f"    bin#{i}: xy=({bx:.3f},{by:.3f}) t=[{ft}..{lt}] max_area={ma:.1f}")

    key_ts = sorted(set(c["obs"][0][0] for c in cube_clusters))
    if key_ts:
        tiles = []
        for t in key_ts:
            g = ep[f"timestep_{t}"]
            fr_f = pg.frame_from_h5(g, "front", step=t)
            fr_w = pg.frame_from_h5(g, "wrist", step=t)
            sc_f = pg.detect(fr_f)
            sc_w = pg.detect(fr_w)
            im_f = pg.draw_candidates(fr_f.rgb, sc_f.objects, scale=2)
            im_w = pg.draw_candidates(fr_w.rgb, sc_w.objects, scale=2)
            pair = Image.new("RGB", (1024, 512))
            pair.paste(im_f, (0, 0))
            pair.paste(im_w, (512, 0))
            d = ImageDraw.Draw(pair)
            d.rectangle([0, 0, 180, 14], fill=(0,0,0))
            d.text((2, 1), f"{ep_name} t={t} F|W", fill=(255,255,0))
            tiles.append(pair)
        sheet = Image.new("RGB", (1024, 512 * len(tiles)))
        for idx, im in enumerate(tiles):
            sheet.paste(im, (0, idx * 512))
        sheet.save(OUT_DIR / f"{ep_name}_cubes_fw.jpg", quality=85)
