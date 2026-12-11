import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = "<PLUS_DEMOS_DIR>/h5/record_dataset_MoveCube.h5"
OUT_DIR = Path("<DEV_RUNS_DIR>")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def dec(x):
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    if isinstance(x, np.ndarray) and x.dtype.kind in ("S", "O", "U"):
        return [dec(v) for v in x.tolist()]
    return x


def main():
    summary = {}
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            ep = f[ek]
            n = len([k for k in ep.keys() if k.startswith("timestep_")])
            seed = int(ep["setup/seed"][()])
            variant = dec(ep["setup/variant"][()])
            task_goal = dec(ep["setup/task_goal"][()])
            is_vid, eefs, grips, subgoals, native_steps = [], [], [], [], []
            prev_sg = None
            for t in range(n):
                g = ep[f"timestep_{t}"]
                v = bool(g["info/is_video_demo"][()])
                is_vid.append(v)
                eef = np.asarray(g["obs/eef_state"][()], dtype=float)
                eefs.append(eef)
                gs = np.asarray(g["obs/gripper_state"][()], dtype=float)
                grips.append(float(np.mean(gs)))
                sg = str(dec(g["info/simple_subgoal"][()]))
                ns = int(g["info/native_control_step"][()])
                native_steps.append(ns)
                bd = bool(g["info/is_subgoal_boundary"][()])
                if sg != prev_sg or bd:
                    subgoals.append({
                        "t": t, "vid": v, "native_step": ns, "boundary": bd, "sg": sg,
                        "eef": np.round(eef[:3], 4).tolist(), "grip": round(float(np.mean(gs)), 4)
                    })
                    prev_sg = sg
            eefs = np.array(eefs)
            grips = np.array(grips)
            nv = int(sum(is_vid))
            ne = n - nv
            print(f"=== {ek} seed={seed} variant={variant} nv={nv} ne={ne} total={n} ===")
            print(f"  goal: {task_goal}")
            for s in subgoals:
                t_i = s["t"]
                v_i = s["vid"]
                ns_i = s["native_step"]
                bd_i = s["boundary"]
                g_i = s["grip"]
                e_i = s["eef"]
                sg_i = s["sg"]
                print(f"  t={t_i:4d} vid={str(v_i):5s} ns={ns_i:4d} bd={str(bd_i):5s} grip={g_i:.4f} eef={e_i} | {sg_i}")

            vid_idx = np.linspace(0, max(0, nv - 1), 12, dtype=int).tolist() if nv > 0 else []
            exe_idx = np.linspace(nv, n - 1, 12, dtype=int).tolist()
            for phase, idxs in [("vid", vid_idx), ("exe", exe_idx)]:
                if not idxs:
                    continue
                cols = 4
                rows = (len(idxs) + cols - 1) // cols
                sheet = Image.new("RGB", (cols * 512, rows * 256))
                for k, t in enumerate(idxs):
                    g = ep[f"timestep_{t}"]
                    fr_rgb = Image.fromarray(np.asarray(g["obs/front_rgb"][()], dtype=np.uint8))
                    wr_rgb = Image.fromarray(np.asarray(g["obs/wrist_rgb"][()], dtype=np.uint8))
                    tile = Image.new("RGB", (512, 256))
                    tile.paste(fr_rgb, (0, 0))
                    tile.paste(wr_rgb, (256, 0))
                    d = ImageDraw.Draw(tile)
                    d.rectangle([0, 0, 260, 14], fill=(0, 0, 0))
                    d.text((2, 1), f"t={t} ns={native_steps[t]} g={grips[t]:.3f} z={eefs[t,2]:.3f}", fill=(255, 255, 0))
                    r, c = divmod(k, cols)
                    sheet.paste(tile, (c * 512, r * 256))
                sheet.save(OUT_DIR / f"{ek}_{variant}_{phase}.jpg", quality=85)

            # Also inspect plus_geo objects at t=0 (video start), t=nv (exec start), and t=n-1 (exec end)
            for label, t_check in [("vid0", 0), ("exe0", nv), ("end", n - 1)]:
                fr = pg.frame_from_h5(ep[f"timestep_{t_check}"], "front", step=t_check)
                sc = pg.detect(fr)
                print(f"  geo {label} (t={t_check}): {len(sc.objects)} objs, {len(sc.dropped)} dropped")
                for ob in sc.objects:
                    print(f"    id={ob.id} xy=({ob.xy[0]:.3f},{ob.xy[1]:.3f}) top={ob.top:.3f} area={ob.area:.1f} L={ob.length:.3f} W={ob.width:.3f} yaw={np.rad2deg(ob.yaw):.0f} shape={ob.shape} kind={ob.kind} col={ob.colour['name']}")

            summary[ek] = {"seed": seed, "variant": variant, "nv": nv, "ne": ne, "goal": task_goal, "subgoals": subgoals}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Wrote summary and contact sheets to", OUT_DIR)


if __name__ == "__main__":
    main()
