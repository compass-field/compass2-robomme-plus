import os, sys, json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmaskSwap.h5")
OUT_DIR = Path("<WORK_DIR>/ana/demos")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def read_str(ds):
    v = ds[()]
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 0:
        x = v.item()
        return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, np.bytes_)) else str(x)
    return str(v)

f = h5py.File(H5_PATH, "r")
summary = {}
for ep_name in sorted(f.keys()):
    e = f[ep_name]
    s = e["setup"]
    info_ep = {
        "seed": int(s["seed"][()]),
        "difficulty": read_str(s["difficulty"]) if "difficulty" in s else "?",
        "variant": read_str(s["variant"]) if "variant" in s else "",
        "task_goal": read_str(s["task_goal"]) if "task_goal" in s else "?",
        "control_freq": float(s["control_freq"][()]) if "control_freq" in s else 20.0,
    }
    ts = sorted([int(k.split("_")[1]) for k in e.keys() if k.startswith("timestep_")])
    n = len(ts)
    vid_flags = []
    subgoals = []
    eefs = []
    grips = []
    native_steps = []
    last_sg = None
    for t in ts:
        g = e[f"timestep_{t}"]
        iv = bool(g["info/is_video_demo"][()])
        vid_flags.append(iv)
        sg = read_str(g["info/simple_subgoal"])
        sgo = read_str(g["info/simple_subgoal_online"])
        bnd = bool(g["info/is_subgoal_boundary"][()])
        ns = int(g['info/native_control_step'][()])
        native_steps.append(ns)
        eef = np.array(g["obs/eef_state"], dtype=float)
        grip = np.array(g["obs/gripper_state"], dtype=float)
        eefs.append(eef)
        grips.append(float(np.mean(grip)))
        if sg != last_sg or bnd:
            subgoals.append({"t": t, "native": ns, "video": iv, "boundary": bnd, "sg": sg, "sgo": sgo,
                             "eef_z": round(float(eef[2]), 4), "grip": round(float(np.mean(grip)), 4)})
            last_sg = sg

    nv = sum(vid_flags)
    eefs = np.array(eefs)
    grips = np.array(grips)

    # Sample frames densely in video (every 10 frames + boundaries) and execution
    vid_samples = sorted(set(list(range(0, nv, 16)) + [max(0, nv-1)]))
    exec_samples = sorted(set(list(range(nv, n, max(1, (n - nv)//12))) + [nv, n-1]))
    
    def make_sheet(indices, fname):
        cols = 6
        rows = (len(indices) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 512, rows * 256), "black")
        for idx, t in enumerate(indices):
            g = e[f"timestep_{t}"]
            fr_rgb = Image.fromarray(np.array(g["obs/front_rgb"], dtype=np.uint8))
            wr_rgb = Image.fromarray(np.array(g["obs/wrist_rgb"], dtype=np.uint8))
            pair = Image.new("RGB", (512, 256))
            pair.paste(fr_rgb, (0, 0))
            pair.paste(wr_rgb, (256, 0))
            d = ImageDraw.Draw(pair)
            sg = read_str(g["info/simple_subgoal"])[:38]
            d.rectangle([0, 0, 512, 16], fill=(0, 0, 0))
            d.text((2, 2), f"t={t} ns={int(g['info/native_control_step'][()])} {sg}", fill=(255, 255, 0))
            r, c = divmod(idx, cols)
            sheet.paste(pair, (c * 512, r * 256))
        sheet.save(OUT_DIR / fname, quality=85)

    make_sheet(vid_samples, f"{ep_name}_video.jpg")
    make_sheet(exec_samples, f"{ep_name}_exec.jpg")

    # Measure plus_geo objects at key frames: start of vid, middle of vid, end of vid, start of exec, mid exec
    geo_stats = []
    check_ts = [0, min(nv-1, 32), min(nv-1, 63), max(0, nv-1), nv, nv + (n-nv)//3, n-1]
    for t in sorted(set(check_ts)):
        g = e[f"timestep_{t}"]
        fr_f = pg.frame_from_h5(g, "front", step=t)
        sc_f = pg.detect(fr_f)
        objs_info = [{
            "id": o.id, "xy": [round(float(x), 3) for x in o.xy],
            "top": round(float(o.top), 3), "area_cm2": round(float(o.area*1e4), 1),
            "l_cm": round(float(o.length*100), 1), "w_cm": round(float(o.width*100), 1),
            "col": o.colour["name"], "kind": o.kind
        } for o in sc_f.objects]
        drop_info = [{"xy": [round(float(x), 3) for x in o.xy], "top": round(float(o.top), 3),
                      "area_cm2": round(float(o.area*1e4), 1), "kind": o.kind} for o in sc_f.dropped]
        geo_stats.append({"t": t, "video": t < nv, "n_obj": len(objs_info), "n_drop": len(drop_info),
                          "objs": objs_info, "dropped": drop_info, "warnings": sc_f.warnings})

    # Expert motion profile during execution
    exec_z = eefs[nv:, 2]
    exec_grip = grips[nv:]
    info_ep["n_total"] = n
    info_ep["n_video"] = nv
    info_ep["n_exec"] = n - nv
    info_ep["subgoals"] = subgoals
    info_ep["exec_z_min"] = round(float(exec_z.min()), 4)
    info_ep["exec_z_max"] = round(float(exec_z.max()), 4)
    info_ep["exec_grip_min"] = round(float(exec_grip.min()), 4)
    info_ep["exec_grip_max"] = round(float(exec_grip.max()), 4)
    info_ep["geo_stats"] = geo_stats
    summary[ep_name] = info_ep

(OUT_DIR / "demo_summary.json").write_text(json.dumps(summary, indent=2))
print("DONE", {k: (v["difficulty"], v["variant"], v["n_video"], v["n_exec"], v["task_goal"]) for k, v in summary.items()})
