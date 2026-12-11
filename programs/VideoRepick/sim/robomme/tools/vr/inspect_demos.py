import h5py, json, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

f = h5py.File("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoRepick.h5", "r")
out_dir = Path("<WORK_DIR>/ana/demos")
out_dir.mkdir(parents=True, exist_ok=True)

for ep in sorted(f.keys()):
    g = f[ep]
    print(f"\n=== {ep} ===")
    goal = g["setup/task_goal"][()]
    if hasattr(goal, "tolist"):
        goal = [x.decode() if isinstance(x, bytes) else x for x in goal.tolist()]
    print(f"  goal: {goal}")
    print(f"  difficulty: {g['setup/difficulty'][()]}")
    print(f"  seed: {g['setup/seed'][()]}")
    print(f"  variant: {g['setup/variant'][()]}")
    print(f"  metadata: {g['setup/episode_metadata'][()]}")
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    print(f"  total_timesteps: {len(ts)}")
    prev_sg = None
    prev_demo = None
    eefs, fingers, rgbs_front, rgbs_wrist = [], [], [], []
    video_len = 0
    for idx_s in ts:
        i = int(idx_s.split("_")[1])
        t = g[idx_s]
        is_demo = bool(t["info/is_video_demo"][()])
        if is_demo:
            video_len += 1
        sg = t["info/simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode()
        gsg = t["info/grounded_subgoal"][()]
        if isinstance(gsg, bytes): gsg = gsg.decode()
        ncs = int(t["info/native_control_step"][()])
        eef = np.asarray(t["obs/eef_state"][()], dtype=float)
        finger = float(np.mean(t["obs/gripper_state"][()]))
        eefs.append(eef)
        fingers.append(finger)
        rgbs_front.append(np.asarray(t["obs/front_rgb"][()]))
        rgbs_wrist.append(np.asarray(t["obs/wrist_rgb"][()]))
        if is_demo != prev_demo or sg != prev_sg:
            print(f"    t={i:4d} native={ncs:4d} is_demo={str(is_demo):5s} sg={sg!r} gsg={gsg!r} eef={np.round(eef[:3],3).tolist()} finger={finger:.4f}")
            prev_demo = is_demo
            prev_sg = sg
    last = g[ts[-1]]
    print(f"    LAST t={len(ts)-1} native={int(last['info/native_control_step'][()])} is_demo={bool(last['info/is_video_demo'][()])}")
    print(f"    video_len={video_len}, exec_len={len(ts)-video_len}")
    picks = sorted(set(list(range(0, video_len, max(1, video_len // 12))) + [video_len - 1, video_len] + list(range(video_len, len(ts), max(1, (len(ts) - video_len) // 12))) + [len(ts) - 1]))
    cols = 6
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 256, rows * 256), (0, 0, 0))
    for k, idx in enumerate(picks):
        im = Image.fromarray(rgbs_front[idx])
        d = ImageDraw.Draw(im)
        color = (255, 80, 80) if idx < video_len else (80, 255, 80)
        d.rectangle([0, 0, 120, 14], fill=(0, 0, 0))
        d.text((2, 1), f"t={idx} {'V' if idx < video_len else 'E'}", fill=color)
        r, c = divmod(k, cols)
        sheet.paste(im, (c * 256, r * 256))
    sheet.save(out_dir / f"{ep}_sheet.jpg", quality=85)
