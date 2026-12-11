import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = "<PLUS_DEMOS_DIR>/h5/record_dataset_PickXtimes.h5"
OUT_DIR = Path("<WORK_DIR>/ana")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def decode_str(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return str(v)


def analyze():
    with h5py.File(H5_PATH, "r") as f:
        for ep_name in sorted(f.keys()):
            g = f[ep_name]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            T = len(ts)
            goal = decode_str(g["setup/task_goal"][0])
            print(f"\n==================== {ep_name} (T={T}) ====================")
            print("Goal:", goal)

            eefs = np.array([g[f"{t}/obs/eef_state"][()] for t in ts])
            fingers = np.array([g[f"{t}/obs/gripper_state"][()][0] for t in ts])
            g_cmd = np.array([g[f"{t}/action/joint_action"][()][7] for t in ts])
            is_vid = np.array([bool(g[f"{t}/info/is_video_demo"][()]) for t in ts])
            subgoals = [decode_str(g[f"{t}/info/simple_subgoal"][()]) for t in ts]
            grounded = [decode_str(g[f"{t}/info/grounded_subgoal"][()]) for t in ts]
            print(f"video_demo frames: {int(is_vid.sum())}/{T}")

            segs = []
            start = 0
            for i in range(1, T):
                if subgoals[i] != subgoals[i - 1]:
                    segs.append((start, i - 1, subgoals[start], grounded[start]))
                    start = i
            segs.append((start, T - 1, subgoals[start], grounded[start]))

            print(f"Subgoal segments ({len(segs)}):")
            for idx, (s0, s1, sg, gr) in enumerate(segs):
                seg_eef = eefs[s0:s1 + 1]
                seg_f = fingers[s0:s1 + 1]
                speeds = np.linalg.norm(np.diff(seg_eef[:, :3], axis=0), axis=1) if s1 > s0 else np.array([0.0])
                print(
                    f"  [{idx:02d}] t={s0:4d}..{s1:4d} (len={s1-s0+1:3d}) | "
                    f"z=[{seg_eef[:,2].min():.3f},{seg_eef[:,2].max():.3f}] end_z={seg_eef[-1,2]:.3f} | "
                    f"f=[{seg_f.min():.4f},{seg_f.max():.4f}] end_f={seg_f[-1]:.4f} | "
                    f"v_med={np.median(speeds):.4f} v_max={speeds.max():.4f} | {sg}"
                )
                if "place" in sg.lower() or "press" in sg.lower():
                    min_z_idx = int(np.argmin(seg_eef[:, 2]))
                    open_idxs = np.where(np.diff(g_cmd[s0:s1 + 1]) > 0.5)[0]
                    open_t = int(open_idxs[0]) if len(open_idxs) else -1
                    closed_idxs = np.where(seg_f <= 0.02)[0]
                    last_closed = int(closed_idxs[-1]) if len(closed_idxs) else -1
                    print(
                        f"       detail: min_z={seg_eef[min_z_idx,2]:.3f}@+{min_z_idx}, "
                        f"cmd_open@+{open_t}, last_closed@+{last_closed}, "
                        f"post_release_steps={(s1-s0)-last_closed if last_closed>=0 else -1}, "
                        f"end_xy=({seg_eef[-1,0]:.3f},{seg_eef[-1,1]:.3f})"
                    )

            sample_ts = sorted(set([0, T - 1] + [s0 for s0, _, _, _ in segs] + [s1 for _, s1, _, _ in segs] + list(range(0, T, 20))))
            print(f"\nTracking scene objects across {len(sample_ts)} sampled steps:")
            target_track = []
            button_track = []
            cube_tracks = {}
            for t in sample_ts:
                fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
                sc = pg.detect(fr)
                if t == 0:
                    summary = [(o.id, o.colour["name"], round(o.top, 3), round(o.area, 1), [round(v, 3) for v in o.xy]) for o in sc.objects]
                    print(f"  t={t:4d} initial objects ({len(sc.objects)}): {summary}")
                targets = [o for o in sc.objects if o.top <= 0.016 and o.area >= 20.0]
                buttons = [o for o in sc.objects if 0.025 <= o.top <= 0.037 and o.area >= 35.0]
                cubes = [o for o in sc.objects if o.top >= 0.036 and o.area < 32.0]
                if targets:
                    # pick closest to previous or all
                    for tg in targets:
                        if not target_track or np.linalg.norm(np.array(tg.xy) - np.array(target_track[-1][1])) > 0.015:
                            target_track.append((t, [round(float(v), 3) for v in tg.xy], tg.colour["name"], round(float(tg.top), 3), round(float(tg.area), 1)))
                if buttons:
                    for bt in buttons:
                        if not button_track or np.linalg.norm(np.array(bt.xy) - np.array(button_track[-1][1])) > 0.015:
                            button_track.append((t, [round(float(v), 3) for v in bt.xy], bt.colour["name"], round(float(bt.top), 3), round(float(bt.area), 1)))
                for c in cubes:
                    cname = c.colour["name"]
                    if cname not in cube_tracks:
                        cube_tracks[cname] = [(t, [round(float(v), 3) for v in c.xy])]
                    else:
                        if np.linalg.norm(np.array(c.xy) - np.array(cube_tracks[cname][-1][1])) > 0.02:
                            cube_tracks[cname].append((t, [round(float(v), 3) for v in c.xy]))

            print("  Target track (>1.5cm moves):", target_track)
            print("  Button track (>1.5cm moves):", button_track)
            for cname, tr in sorted(cube_tracks.items()):
                print(f"  Cube {cname} moves (>2cm): {tr}")

            picks = [s0 for s0, _, _, _ in segs[:11]] + [T - 1]
            tiles = []
            for p in picks:
                fr = pg.frame_from_h5(g[f"timestep_{p}"], "front", p)
                sc = pg.detect(fr)
                im = pg.draw_candidates(fr.rgb, sc.objects, scale=1)
                d = ImageDraw.Draw(im)
                d.text((4, 4), f"t={p} n={len(sc.objects)}", fill=(255, 255, 0))
                tiles.append(im)
            cols = 4
            rows = (len(tiles) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * 256, rows * 256))
            for idx, im in enumerate(tiles):
                sheet.paste(im, ((idx % cols) * 256, (idx // cols) * 256))
            sheet.save(OUT_DIR / f"{ep_name}_sheet.jpg")
            print("  Saved", OUT_DIR / f"{ep_name}_sheet.jpg")


if __name__ == "__main__":
    analyze()
