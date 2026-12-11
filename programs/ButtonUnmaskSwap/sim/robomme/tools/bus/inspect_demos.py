import json, sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_ButtonUnmaskSwap.h5")
OUT_DIR = Path("<DEV_RUNS_DIR>")
OUT_DIR.mkdir(parents=True, exist_ok=True)

f = h5py.File(H5_PATH, "r")
summary = {}

for ep in sorted(f.keys()):
    g = f[ep]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n = len(ts)
    goal = g["setup/task_goal"][()][0]
    if isinstance(goal, bytes):
        goal = goal.decode()
    diff = g["setup/difficulty"][()]
    if isinstance(diff, bytes):
        diff = diff.decode()
    meta = json.loads(g["setup/episode_metadata"][()].decode() if isinstance(g["setup/episode_metadata"][()], bytes) else str(g["setup/episode_metadata"][()]))

    transitions = []
    prev_sg = None
    eefs, grips, native_steps = [], [], []
    for t in range(n):
        ti = g[ts[t]]
        sg = ti["info/simple_subgoal"][()]
        if isinstance(sg, bytes):
            sg = sg.decode()
        nc = int(ti["info/native_control_step"][()])
        eef = ti["obs/eef_state"][()]
        grip = float(np.mean(ti["obs/gripper_state"][()]))
        eefs.append(eef[:3])
        grips.append(grip)
        native_steps.append(nc)
        if sg != prev_sg:
            transitions.append((t, nc, round(grip, 4), [round(float(x), 3) for x in eef[:3]], sg))
            prev_sg = sg

    eefs = np.array(eefs)
    grips = np.array(grips)
    max_speed = float(np.max(np.linalg.norm(np.diff(eefs, axis=0), axis=1))) * 20.0

    sample_ts = sorted(set(list(range(0, min(n, 320), 10)) + list(range(320, n, 40)) + [n - 1]))
    early_rows = []
    for t in sample_ts:
        fr = pg.frame_from_h5(g[ts[t]], "front", step=t)
        sc = pg.detect(fr)
        btns = [o for o in sc.objects if o.area > 40]
        bins = [o for o in sc.objects if 20 < o.area <= 40 and o.top > 0.05]
        cubes = [o for o in sc.objects if o.area <= 20]
        early_rows.append({
            "t": t, "native": native_steps[t],
            "n_total": len(sc.objects), "n_btns": len(btns),
            "n_bins": len(bins), "n_cubes": len(cubes),
            "objs": [(o.id, o.colour["name"], round(o.top, 3), round(o.area, 1), [round(float(v), 3) for v in o.xy]) for o in sc.objects],
        })

    print(f"=== {ep} ({diff}, len={n}, native_end={native_steps[-1]}) ===")
    print(f"  goal: {goal}")
    print(f"  meta: {meta}")
    print("  transitions:")
    for tr in transitions:
        print(f"    t={tr[0]:4d} native={tr[1]:4d} grip={tr[2]:.4f} eef={tr[3]} sg={tr[4]!r}")
    print("  sampled frames:")
    for r in early_rows:
        rt, rnat, rtot, rbt, rbn, rcb = r["t"], r["native"], r["n_total"], r["n_btns"], r["n_bins"], r["n_cubes"]
        print(f"    t={rt:4d} (nat={rnat:4d}): total={rtot:2d} btns={rbt} bins={rbn} cubes={rcb}")
        if rt in (0, 60, 80, 100, 120, 160, 180, 200, 260, 400, 600, n - 1):
            for o in r["objs"]:
                print(f"       id={o[0]:2d} col={o[1]:7s} top={o[2]:.3f} area={o[3]:5.1f} xy={o[4]}")

    key_ts = sorted(set([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280] + [tr[0] for tr in transitions] + [n-1]))
    key_ts = [t for t in key_ts if 0 <= t < n][:24]
    tiles = []
    for t in key_ts:
        fr = pg.frame_from_h5(g[ts[t]], "front", step=t)
        sc = pg.detect(fr)
        im = pg.draw_candidates(fr.rgb, sc.objects, scale=2)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 220, 16], fill=(0, 0, 0))
        d.text((2, 2), f"{ep} t={t} nat={native_steps[t]} n={len(sc.objects)}", fill=(255, 255, 255))
        tiles.append(im)
    cols = 6
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 512, rows_n * 512), "black")
    for idx, im in enumerate(tiles):
        sheet.paste(im, ((idx % cols) * 512, (idx // cols) * 512))
    sheet.save(OUT_DIR / f"{ep}_sheet.jpg", quality=85)

    summary[ep] = {"diff": diff, "len": n, "goal": goal, "transitions": transitions, "max_speed_mps": round(max_speed, 3)}

(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
print("Saved sheets to", OUT_DIR)
