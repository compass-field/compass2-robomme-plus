"""RoboMME-Plus adapter: run the COMPASS runtime on an episode served through the PlusSim interface.

The Plus simulator is reached only through a PlusSim-like object (`status`, `reset`, `observe`, `frames`,
`step`, `close`; see tools/plus_sim.py of the development harness). This module

  - parses the observation packets into the runtime's `StepObs` (front/wrist RGB, front depth in millimetres,
    front extrinsic, joints, TCP pose, finger opening);
  - reads the conditioning video with `frames(start, count)`;
  - writes the same layout dump as dump_reset.py, so the compile step and the task field run unchanged;
  - provides `PlusEpisode`, a drop-in replacement of runtime.Episode for runtime.run_episode.

Kinematics: the Panda model of ManiSkill (panda_v3.urdf, TCP link panda_hand_tcp) with the robot base at
(-0.615, 0, 0), identity rotation. The base pose is robot calibration, read once from the original RoboMME
environment; on the released Plus demonstrations FK of the recorded joints reproduces the recorded TCP to
better than 0.1 mm (work/ana/fkcheck.py), so the same calibration holds on Plus.

No simulator state is read: only the observation packet, as a robot would have it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from perception import describe as describe_regions, detect_regions, overlay

BASE_POSE = np.array([-0.615, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])      # robot base (x, y, z, qw, qx, qy, qz), world frame
# Front camera world-to-camera extrinsic of RoboMME (identical in the original benchmark and in every Plus
# demonstration frame); used only if a packet carries no front extrinsic.
FRONT_EXTRINSIC = np.array([[0.0, 1.0, 0.0, 0.0],
                            [0.8944272, 0.0, -0.4472136, -0.0894426],
                            [-0.4472138, 0.0, -0.8944272, 0.4919350]])
PANDA_LINKS = ['panda_link0', 'panda_link1', 'panda_link2', 'panda_link3', 'panda_link4', 'panda_link5', 'panda_link6',
               'panda_link7', 'panda_link8', 'panda_hand', 'panda_hand_tcp', 'panda_leftfinger', 'panda_rightfinger',
               'camera_base_link', 'camera_link']
PANDA_JOINTS = ['panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4', 'panda_joint5', 'panda_joint6',
                'panda_joint7', 'panda_finger_joint1', 'panda_finger_joint2']


# ---------------------------------------------------------------------------------------------------------
# Observation packets
# ---------------------------------------------------------------------------------------------------------
def _flatten(obj, prefix="", out=None):
    """Flatten nested dicts into {"a/b/c": value}; lists of dicts are not descended."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, f"{prefix}/{k}" if prefix else str(k), out)
    else:
        out[prefix] = obj
    return out


def _last(v, inner_ndim):
    """Return the latest sample of a value that is either one sample or a list/stack of samples."""
    if isinstance(v, (list, tuple)):
        if not v:
            return None
        if all(isinstance(x, (int, float, np.integer, np.floating)) for x in v) and inner_ndim == 1:
            return np.asarray(v, dtype=float)
        return _last(v[-1], inner_ndim)
    a = np.asarray(v)
    if a.dtype == object:
        return None
    while a.ndim > inner_ndim and a.shape[0] >= 1:
        if inner_ndim == 3 and a.ndim == 3:
            break
        a = a[-1]
    return a


def _find(flat, must, any_of=(), exclude=()):
    """Return the first value whose key contains every word of `must`, one of `any_of`, none of `exclude`."""
    for k, v in flat.items():
        kl = k.lower()
        if all(m in kl for m in must) and (not any_of or any(a in kl for a in any_of)) and not any(x in kl for x in exclude):
            return k, v
    return None, None


def world_to_camera(c2w):
    """World-to-camera 3x4 (OpenCV axes: x right, y down, z forward, as perception.project uses) from a 4x4
    camera-to-world pose in either the OpenCV or the OpenGL convention (the one that puts the table origin in
    front of the camera is used)."""
    c2w = np.asarray(c2w, dtype=float).reshape(4, 4)
    w2c = np.linalg.inv(c2w)[:3]
    if (w2c[:, :3] @ np.zeros(3) + w2c[:, 3])[2] <= 0:      # OpenGL camera (looks along -z): flip y and z
        w2c = np.diag([1.0, -1.0, -1.0]) @ w2c
    return w2c


def parse_packet(raw) -> dict:
    """Parse one observation packet (live observation or conditioning-video frame) into standard fields.

    Returns:
        dict with rgb (H,W,3 uint8), wrist, depth (H,W millimetres, float), extrinsic (3x4), joints (7),
        eef (6: xyz rpy or None), finger (one finger's opening in metres), plus `keys` (the packet's own keys).
    """
    flat = _flatten(raw) if isinstance(raw, dict) else {}
    out = {"keys": sorted(flat)}
    _, rgb = _find(flat, ["front"], ["rgb", "image", "color"], ["depth", "intr", "extr"])
    _, wrist = _find(flat, ["wrist"], ["rgb", "image", "color"], ["depth", "intr", "extr"])
    _, depth = _find(flat, ["front", "depth"], (), ["wrist"])
    _, ext = _find(flat, ["front", "extrinsic"])
    _, joints = _find(flat, ["joint"], ["state", "pos", "q"], ["action", "vel", "target"])
    _, eef = _find(flat, [], ["eef_state", "tcp", "eef_pose", "ee_pose"], ["action", "raw", "target"])
    _, grip = _find(flat, ["gripper"], ["state", "width", "position", "opening"], ["action", "close", "cmd"])
    out["rgb"] = None if rgb is None else np.ascontiguousarray(_last(rgb, 3)).astype(np.uint8)
    out["wrist"] = None if wrist is None else np.ascontiguousarray(_last(wrist, 3)).astype(np.uint8)
    if depth is not None:
        d = np.asarray(_last(depth, 3) if np.asarray(depth).ndim >= 4 or isinstance(depth, list) else depth, dtype=np.float64)
        d = d.squeeze()
        if d.ndim == 3:
            d = d[-1]
        if np.nanmax(d) < 20.0:            # metres -> millimetres
            d = d * 1000.0
        out["depth"] = d
    else:
        out["depth"] = None
    e = None if ext is None else np.asarray(_last(ext, 2), dtype=float)
    out["extrinsic_source"] = "extrinsic"
    if e is None or e.shape != (3, 4):
        _, c2w = _find(flat, ["front", "camera_to_world"])
        e = None if c2w is None else world_to_camera(np.asarray(_last(c2w, 2), dtype=float))
        out["extrinsic_source"] = "camera_to_world"
    if e is None:
        e, out["extrinsic_source"] = FRONT_EXTRINSIC.copy(), "constant"
    out["extrinsic"] = e
    _, K = _find(flat, ["front", "intrinsic"])
    out["intrinsics"] = None if K is None else np.asarray(_last(K, 2), dtype=float)
    # Wrist RGB-D (for trackers that use the wrist camera; others ignore it). The camera-to-world pose
    # is converted with the axis convention found for the front camera of the same packet.
    _, wdep = _find(flat, ["wrist", "depth"])
    out["wrist_depth"] = None
    if wdep is not None:
        wd = np.asarray(wdep, dtype=np.float64).squeeze()
        if wd.ndim == 3:
            wd = wd[-1]
        out["wrist_depth"] = wd * 1000.0 if np.nanmax(wd) < 20.0 else wd
    _, wext = _find(flat, ["wrist", "extrinsic"])
    we = None if wext is None else np.asarray(_last(wext, 2), dtype=float)
    if we is None or we.shape != (3, 4):
        _, wc2w = _find(flat, ["wrist", "camera_to_world"])
        _, fc2w = _find(flat, ["front", "camera_to_world"])
        we = None
        if wc2w is not None:
            w2c = np.linalg.inv(np.asarray(_last(wc2w, 2), dtype=float).reshape(4, 4))[:3]
            if fc2w is not None:
                f2c = np.linalg.inv(np.asarray(_last(fc2w, 2), dtype=float).reshape(4, 4))[:3]
                if (f2c[:, 3])[2] <= 0:          # the front pose is OpenGL: so is the wrist pose
                    w2c = np.diag([1.0, -1.0, -1.0]) @ w2c
            we = w2c
    out["wrist_extrinsic"] = we
    _, wK = _find(flat, ["wrist", "intrinsic"])
    out["wrist_intrinsics"] = None if wK is None else np.asarray(_last(wK, 2), dtype=float)
    out["joints"] = None if joints is None else np.asarray(_last(joints, 1), dtype=float)[:7]
    out["eef"] = None if eef is None else np.asarray(_last(eef, 1), dtype=float)[:6]
    if grip is not None:
        g = np.asarray(_last(grip, 1), dtype=float).reshape(-1)
        out["finger"] = float(g[0]) if g.max() <= 0.05 else 0.04 * float(g[0])   # normalised 0..1 -> metres
    else:
        out["finger"] = None
    for key in ("terminated", "truncated", "status", "success", "failure_reason", "error_message"):
        k, v = _find(flat, [key])
        if isinstance(v, (list, tuple)) and len(v) == 1:
            v = v[0]
        if isinstance(v, np.ndarray) and v.size == 1:
            v = v.reshape(-1)[0]
        if isinstance(v, np.generic):
            v = v.item()
        out[key] = v if isinstance(v, (str, bool, int, float, type(None))) else str(v)
    _, lim = _find(flat, [], ["max_control_steps", "step_limit", "max_steps"])
    out["step_limit"] = int(lim) if isinstance(lim, (int, np.integer)) and not isinstance(lim, bool) else None
    k, goal = _find(flat, [], ["task_goal", "goal", "instruction", "language"])
    if isinstance(goal, (list, tuple)) and goal:
        goal = goal[0]
    out["goal"] = goal if isinstance(goal, str) else None
    return out


def describe_packet(raw, depth=0) -> dict:
    """Describe a packet's structure (keys, types, shapes) for the run record."""
    if isinstance(raw, dict):
        return {k: describe_packet(v, depth + 1) for k, v in raw.items()} if depth < 4 else "dict"
    if isinstance(raw, (list, tuple)):
        return {"list": len(raw), "first": describe_packet(raw[0], depth + 1) if raw else None}
    if isinstance(raw, np.ndarray):
        return f"ndarray{list(raw.shape)} {raw.dtype}"
    if isinstance(raw, str):
        return f"str {raw[:120]!r}"
    return f"{type(raw).__name__} {raw!r}"[:160]


# ---------------------------------------------------------------------------------------------------------
# Kinematics without the simulator object
# ---------------------------------------------------------------------------------------------------------
class PlusKinematics:
    """Forward and inverse kinematics of the Panda (same interface as runtime.Kinematics)."""

    def __init__(self):
        import mani_skill
        import mplib
        urdf = os.path.join(os.path.dirname(mani_skill.__file__), "assets", "robots", "panda", "panda_v3.urdf")
        self.pl = mplib.Planner(urdf=urdf, srdf=urdf.replace(".urdf", ".srdf"), user_link_names=PANDA_LINKS,
                                user_joint_names=PANDA_JOINTS, move_group="panda_hand_tcp")
        self.pl.set_base_pose(BASE_POSE.copy())
        self.model = self.pl.pinocchio_model
        self.link = self.pl.move_group_link_id
        self.base_p, self.base_q = BASE_POSE[:3].copy(), BASE_POSE[3:].copy()
        self.offset = np.zeros(3)

    @staticmethod
    def _rot(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def fk_pose(self, q7):
        full = np.concatenate([np.asarray(q7, dtype=np.float64)[:7], [0.04, 0.04]])
        self.model.compute_forward_kinematics(full)
        pose = np.asarray(self.model.get_link_pose(self.link))
        return self._rot(self.base_q) @ pose[:3] + self.base_p, pose[3:]

    def fk(self, q7):
        return self.fk_pose(q7)[0] + self.offset

    def calibrate(self, q7, measured_p):
        self.offset = np.zeros(3)
        self.offset = np.asarray(measured_p) - self.fk(q7)
        return self.offset

    def ik(self, p_world, quat_base, seed_q7):
        target = np.asarray(p_world) - self.offset
        goal = np.concatenate([self._rot(self.base_q).T @ (target - self.base_p), quat_base])
        seed = np.concatenate([np.asarray(seed_q7, dtype=np.float64)[:7], [0.04, 0.04]])
        status, sols = self.pl.IK(goal, seed)
        if status != "Success" or len(sols) == 0:
            return None
        return np.asarray(min(sols, key=lambda s: np.max(np.abs(np.asarray(s[:7]) - seed[:7])))[:7])


# ---------------------------------------------------------------------------------------------------------
# Conditioning video and layout dump
# ---------------------------------------------------------------------------------------------------------
def _frame_list(res):
    """Normalise a frames() reply into a list of packets."""
    if isinstance(res, list):
        return res
    if isinstance(res, dict):
        for k in ("frames", "video", "items", "observations"):
            if isinstance(res.get(k), list):
                return res[k]
        # a dict of stacked arrays: split along the first axis
        flat = {k: v for k, v in res.items() if isinstance(v, np.ndarray) and v.ndim >= 1}
        lens = {v.shape[0] for v in flat.values()}
        if len(lens) == 1:
            n = lens.pop()
            return [{k: v[i] for k, v in flat.items()} for i in range(n)]
    return []


def fetch_video(sim, log=print, batch=64, limit=100000):
    """Read every conditioning-video frame with frames(start, count).

    Returns:
        (frames, raw_first): parsed frames (dicts of parse_packet) in order, and the first raw reply (for the record).
    """
    frames, raw_first, start = [], None, 0
    while start < limit:
        try:
            res = sim.frames(start, batch)
        except Exception as exc:          # past the end, or no video
            if start == 0:
                log(f"frames(0, {batch}) failed: {exc!r}")
            break
        if raw_first is None:
            raw_first = res
        lst = _frame_list(res)
        if not lst:
            break
        for k, pk in enumerate(lst):
            p = parse_packet(pk)
            p["src_index"] = None
            for key in ("source_frame_index", "frame_index", "index", "frame"):
                if isinstance(pk, dict) and isinstance(pk.get(key), (int, np.integer)):
                    p["src_index"] = int(pk[key])
                    break
            if p["src_index"] is None:
                p["src_index"] = start + k
            frames.append(p)
        start += len(lst)
        if len(lst) < batch:
            break
    return frames, raw_first


def _sheet(frames, idx, cols=6):
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), "black")
    for n, (f, i) in enumerate(zip(frames, idx)):
        im = Image.fromarray(f)
        ImageDraw.Draw(im).text((4, 2), str(i), fill=(255, 255, 0))
        canvas.paste(im, ((n % cols) * w, (n // cols) * h))
    return canvas


def write_layout_dump(d: Path, video: list, reset: dict, goal: str, extra: dict | None = None, demo_frames: int = 24,
                      task: str = "unknown"):
    """Write a layout dump (the files of dump_reset.py) from parsed video frames and the reset frame.

    Args:
        d: Episode directory to write.
        video: Parsed conditioning-video frames (dicts with rgb, depth, eef, finger or gripper, joints, extrinsic).
        reset: Parsed first execution observation (the frame control starts from).
        goal: The instruction.
        extra: Additional metadata for meta.json.
        task: Task name written to meta.json.

    Returns:
        The metadata written to meta.json.
    """
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    allf = list(video) + [reset]
    front = [f["rgb"] for f in allf]
    meta = {"task": task, "task_goal": [goal], "n_reset_frames": len(allf), "n_video_frames": len(video),
            "front_camera_extrinsic_list_last": np.asarray(reset["extrinsic"], dtype=float).tolist()}
    meta.update(extra or {})

    def finger(f):
        if f.get("finger") is not None:
            return float(f["finger"])
        g = f.get("gripper")
        return float(np.asarray(g).reshape(-1)[0]) if g is not None else np.nan

    Image.fromarray(reset["rgb"]).save(d / "front.png")
    if reset.get("wrist") is not None:
        Image.fromarray(reset["wrist"]).save(d / "wrist.png")
    np.save(d / "depth.npy", np.asarray(reset["depth"]).astype(np.int16 if np.nanmax(reset["depth"]) < 32000 else np.float32))
    nan6 = np.full(6, np.nan)
    np.savez_compressed(d / "demo.npz", rgb=np.stack(front),
                        depth=np.stack([np.asarray(f["depth"]).squeeze().astype(np.int16) for f in allf]),
                        eef=np.stack([np.asarray(f["eef"], dtype=float)[:6] if f.get("eef") is not None else nan6 for f in allf]),
                        gripper=np.array([[finger(f), finger(f)] for f in allf]),
                        joints=np.stack([np.asarray(f["joints"], dtype=float)[:7] if f.get("joints") is not None else np.full(7, np.nan)
                                         for f in allf]),
                        src_index=np.array([f.get("src_index", k) for k, f in enumerate(allf)]))
    if all(f.get("wrist") is not None for f in allf):
        wkw = {"rgb": np.stack([f["wrist"] for f in allf])}
        if all(f.get("wrist_depth") is not None for f in allf):
            wkw["depth"] = np.stack([np.asarray(f["wrist_depth"]).squeeze().astype(np.int16) for f in allf])
        if all(f.get("wrist_extrinsic") is not None for f in allf):
            wkw["extrinsic"] = np.stack([np.asarray(f["wrist_extrinsic"], dtype=np.float32) for f in allf])
        if reset.get("wrist_intrinsics") is not None:
            wkw["intrinsics"] = np.asarray(reset["wrist_intrinsics"], dtype=np.float32)
        if all(f.get("extrinsic") is not None for f in allf):
            wkw["front_extrinsic"] = np.stack([np.asarray(f["extrinsic"], dtype=np.float32) for f in allf])
        if reset.get("intrinsics") is not None:
            wkw["front_intrinsics"] = np.asarray(reset["intrinsics"], dtype=np.float32)
        np.savez_compressed(d / "demo_wrist.npz", **wkw)
    if len(front) > 1:
        idx = np.unique(np.linspace(0, len(front) - 1, demo_frames).round().astype(int))
        _sheet([front[i] for i in idx], idx).save(d / "demo_sheet.png")
        meta["demo_indices"] = idx.tolist()
    regions = detect_regions(reset["rgb"], np.asarray(reset["depth"]), np.asarray(reset["extrinsic"], dtype=float))
    (d / "regions.json").write_text(json.dumps([r.to_json() for r in regions], indent=1))
    (d / "regions.txt").write_text(describe_regions(regions) + "\n")
    overlay(reset["rgb"], regions).save(d / "overlay.png")
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ---------------------------------------------------------------------------------------------------------
# Episode adapter for runtime.run_episode
def front_wrist(front, wrist):
    """One video frame: the front image with the wrist image beside it (scaled to the front height)."""
    if wrist is None:
        return front
    if wrist.shape[0] != front.shape[0]:
        from PIL import Image
        h = front.shape[0]
        w = int(round(wrist.shape[1] * h / wrist.shape[0]))
        wrist = np.asarray(Image.fromarray(wrist).resize((w, h)))
    return np.concatenate([front, wrist], axis=1)


# ---------------------------------------------------------------------------------------------------------
class PlusEpisode:
    """One Plus episode behind a PlusSim-like object, with the interface of runtime.Episode.

    The reset is done by the caller (it is a counted start); this class receives its reply.
    """

    def __init__(self, sim, reset_reply, client, video: bool = True, max_steps: int | None = None):
        from runtime import StepObs  # noqa: F401  (imported lazily: runtime pulls in the benchmark package)
        self.sim, self.client, self.video = sim, client, video
        self.frames, self.status, self.steps = [], "ongoing", 0
        self.cmd_gripper = 1.0
        self.raw_reset = reset_reply
        p = parse_packet(reset_reply)
        if p["rgb"] is None or p["joints"] is None:
            p = parse_packet(sim.observe())
        self.instruction = p["goal"]
        self.step_limit = p.get("step_limit")      # control step limit of the episode (reset reply)
        self.last_packet = p
        self.obs = self._pack(p)
        self.kin = PlusKinematics()
        self.fk_offset = self.kin.calibrate(self.obs.q, self.obs.p)
        self.home_quat = self.kin.fk_pose(self.obs.q)[1].copy()
        self.restore_orientation = True
        self.max_steps = max_steps
        self.terminal = False
        self.errors = []

    def _pack(self, p):
        from runtime import StepObs
        q = np.asarray(p["joints"], dtype=float)
        if p["eef"] is not None:
            eef = np.asarray(p["eef"], dtype=float)
        else:   # TCP from FK (calibrated kinematics are created after the first packet)
            pos = self.kin.fk(q) if hasattr(self, "kin") else np.full(3, np.nan)
            eef = np.concatenate([pos, np.zeros(3)])
        if self.video and p["rgb"] is not None:
            self.frames.append(front_wrist(p["rgb"], p["wrist"]))
        finger = p["finger"] if p["finger"] is not None else 0.04
        return StepObs(step=self.steps, p=eef[:3], rpy=eef[3:6], q=q, finger=float(finger), cmd_gripper=self.cmd_gripper,
                       rgb=p["rgb"], wrist=p["wrist"], depth=p["depth"], extrinsic=np.asarray(p["extrinsic"], dtype=float),
                       wrist_depth=p.get("wrist_depth"), wrist_extrinsic=p.get("wrist_extrinsic"),
                       wrist_K=p.get("wrist_intrinsics"))

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).copy()
        action[7] = float(np.clip(action[7], -1.0, 1.0))      # the Plus server refuses a gripper outside [-1, 1]
        self.cmd_gripper = float(np.sign(action[7]) or 1.0)
        reply = self.sim.step(action)
        self.steps += 1
        p = parse_packet(reply)
        if p["rgb"] is None or p["joints"] is None:       # a step reply without the observation
            p2 = parse_packet(self.sim.observe())
            for k in ("terminated", "truncated", "status", "success"):
                if p[k] is None:
                    p[k] = p2[k]
            p.update({k: v for k, v in p2.items() if k not in ("terminated", "truncated", "status", "success")})
        self.last_packet = p
        if p.get("error_message"):
            self.errors.append({"step": self.steps, "error_message": str(p["error_message"])[:300]})
        st = p["status"]
        self.status = st if isinstance(st, str) else ("success" if p["success"] is True else self.status)
        self.obs = self._pack(p)
        done = bool(p["terminated"]) or bool(p["truncated"]) or (self.max_steps is not None and self.steps >= self.max_steps)
        self.terminal = done
        return self.obs, done

    def close(self):
        try:
            self.sim.close()
        except Exception:
            pass
