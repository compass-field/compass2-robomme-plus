import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoUnmask.h5")
OUT_DIR = Path("<DEV_RUNS_DIR>")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_val(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return safe_val(v.item())
        return [safe_val(x) for x in v.tolist()]
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    return v


def main():
    f = h5py.File(H5_PATH, "r")
    report = {}
    for ep_name in sorted(f.keys()):
        ep = f[ep_name]
        setup = {k: safe_val(ep["setup"][k][()]) for k in ep["setup"].keys()}
        t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        n = len(t_keys)
        vid_flags = []
        subgoals = []
        eefs = []
        grippers = []
        native_steps = []
        for tk in t_keys:
            g = ep[tk]
            vid = bool(g["info/is_video_demo"][()])
            vid_flags.append(vid)
            sub = safe_val(g["info/subgoal_text"][()]) if "subgoal_text" in g["info"] else ""
            if not sub and "subgoal" in g["info"]:
                sub = safe_val(g["info/subgoal"][()])
            subgoals.append(sub)
            eefs.append(np.asarray(g["obs/eef_state"][()], dtype=float))
            grippers.append(np.asarray(g["obs/gripper_state"][()], dtype=float))
            native_steps.append(int(g["info/native_control_step"][()]) if "native_control_step" in g["info"] else -1)

        # Print info keys of timestep_0
        info_keys = list(ep["timestep_0/info"].keys())
        nv = sum(vid_flags)
        ne = n - nv
        eefs = np.array(eefs)
        grippers = np.array(grippers)

        # Subgoal transitions
        transitions = []
        prev_sub = None
        for idx, (vf, sub) in enumerate(zip(vid_flags, subgoals)):
            if sub != prev_sub:
                transitions.append((idx, "vid" if vf else "exec", sub))
                prev_sub = sub

        # Also check all info fields at boundary frames
        # Run plus_geo across conditioning video and first/key execution frames
        vid_counts = []
        vid_objs = {}
        for t in range(0, nv, max(1, nv // 30)):
            fr = pg.frame_from_h5(ep[f"timestep_{t}"], "front", step=t)
            sc = pg.detect(fr)
            vid_counts.append((t, len(sc.objects), len(sc.dropped), [round(o.top, 3) for o in sc.objects], [o.colour["name"] for o in sc.objects]))
            vid_objs[t] = (fr, sc)
        # Also sample t=0..10 and dense around nv-1..nv+10
        dense_frames = sorted(set(list(range(min(10, nv))) + list(range(max(0, nv - 5), min(n, nv + 10))) + list(np.linspace(0, n - 1, 16, dtype=int))))
        dense_summary = []
        tiles = []
        for t in dense_frames:
            fr = pg.frame_from_h5(ep[f"timestep_{t}"], "front", step=t)
            sc = pg.detect(fr)
            dense_summary.append((t, "V" if t < nv else "E", len(sc.objects), len(sc.dropped),
                                  [(o.id, [round(x, 3) for x in o.xy], round(o.top, 3), round(o.area, 1), o.colour["name"], o.kind) for o in sc.objects]))
            im = pg.draw_candidates(fr.rgb, sc.objects, scale=2)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 200, 14], fill=(0, 0, 0))
            phase = 'V' if t < nv else 'E'
            d.text((2, 1), f"{ep_name} t={t} ({phase}) n={len(sc.objects)}", fill=(255, 255, 255))
            phase = 'V' if t < nv else 'E'
            d.text((2, 1), f"{ep_name} t={t} ({phase}) n={len(sc.objects)}", fill=(255, 255, 255))
            tiles.append(im)

        # Save contact sheet
        cols = 6
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 512, rows * 512), "black")
        for idx, im in enumerate(tiles):
            sheet.paste(im, ((idx % cols) * 512, (idx // cols) * 512))
        sheet.save(OUT_DIR / f"{ep_name}_sheet.jpg", quality=88)

        # Save video-phase contact sheet (24 evenly spaced frames across video)
        v_picks = np.linspace(0, max(0, nv - 1), min(24, max(1, nv)), dtype=int)
        vtiles = []
        for t in v_picks:
            fr = pg.frame_from_h5(ep[f"timestep_{t}"], "front", step=t)
            sc = pg.detect(fr)
            im = pg.draw_candidates(fr.rgb, sc.objects, scale=2)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 200, 14], fill=(0, 0, 0))
            d.text((2, 1), f"V t={t}/{nv} n={len(sc.objects)}", fill=(255, 255, 0))
            vtiles.append(im)
        vrows = (len(vtiles) + cols - 1) // cols
        vsheet = Image.new("RGB", (cols * 512, vrows * 512), "black")
        for idx, im in enumerate(vtiles):
            vsheet.paste(im, ((idx % cols) * 512, (idx // cols) * 512))
        vsheet.save(OUT_DIR / f"{ep_name}_video_sheet.jpg", quality=88)

        # Save execution-phase contact sheet (24 evenly spaced frames across exec)
        e_picks = np.linspace(nv, n - 1, min(24, max(1, ne)), dtype=int)
        etiles = []
        for t in e_picks:
            fr = pg.frame_from_h5(ep[f"timestep_{t}"], "front", step=t)
            sc = pg.detect(fr)
            im = pg.draw_candidates(fr.rgb, sc.objects, scale=2)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 220, 14], fill=(0, 0, 0))
            d.text((2, 1), f"E t={t-nv} ({t}) n={len(sc.objects)} g={grippers[t].mean():.3f}", fill=(0, 255, 255))
            etiles.append(im)
        erows = (len(etiles) + cols - 1) // cols
        esheet = Image.new("RGB", (cols * 512, erows * 512), "black")
        for idx, im in enumerate(etiles):
            esheet.paste(im, ((idx % cols) * 512, (idx // cols) * 512))
        esheet.save(OUT_DIR / f"{ep_name}_exec_sheet.jpg", quality=88)

        # Compute expert kinematics stats
        exec_eef = eefs[nv:]
        exec_g = grippers[nv:].mean(axis=1)
        speed = np.linalg.norm(np.diff(exec_eef[:, :3], axis=0), axis=1) * 20.0 if len(exec_eef) > 1 else np.array([0.0])

        report[ep_name] = {
            "setup": setup,
            "info_keys": info_keys,
            "total_frames": n,
            "video_frames": nv,
            "exec_frames": ne,
            "transitions": transitions,
            "exec_z_min": float(exec_eef[:, 2].min()),
            "exec_z_max": float(exec_eef[:, 2].max()),
            "exec_speed_median": float(np.median(speed)),
            "exec_speed_max": float(np.max(speed)),
            "dense_summary": dense_summary,
        }
        print(f"=== {ep_name} ===")
        print("setup:", json.dumps(setup))
        print("info_keys:", info_keys)
        print(f"frames: total={n}, video={nv}, exec={ne}")
        print("transitions:", transitions)
        print(f"exec_z=[{exec_eef[:, 2].min():.3f}, {exec_eef[:, 2].max():.3f}], speed_med={np.median(speed):.3f}, max={np.max(speed):.3f}")
        for row in dense_summary[:15]:
            print(" ", row[:4], len(row[4]), "objs")

    (OUT_DIR / "demo_report.json").write_text(json.dumps(report, indent=2))
    print("Wrote demo_report.json and contact sheets to", OUT_DIR)


if __name__ == "__main__":
    main()
