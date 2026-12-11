"""Compass2 task module for VideoUnmask (RoboMME-Plus & original RoboMME).

Design:
- Instruction parser extracts ordered colour requirements ("one" vs "all" per colour group).
- Multi-view geometry-first video analyser (`plus_geo` on front + wrist RGB-D, no simulator state)
  detects revealed cubes (0.015 <= top <= 0.052 m) and binds each cube cluster to the covering
  container (0.048 <= top <= 0.118 m) present at execution start. Works for both sequential
  reveal-then-cover (Plus) and simultaneous lift-and-drop (original RoboMME), as well as under
  tall static occluders that block the front camera.
- Evidence self-checks (`evidence_check`) verify container counts, required colours, and binding
  confidence before control. Uncertain evidence triggers `ctx.compile()` (with front+wrist
  candidate & keyframe sheets) or `AnswerSheet.ask()`, degrading via `FallbackLadder` while
  keeping memory.
- Potential field (`field.Stage`) drives approach -> grasp (bounded z_max so policy cannot hover
  high without descending, plus pregrasp channel descent & FailureCounter offset retries) ->
  lift -> putdown (with bounded hover descent) -> retreat per target, protecting all non-target
  containers with freshly constructed `Bump`s.
- `PremiseMonitor` checks target container presence every step using a fast ROI depth check and
  resolves displaced/rearranged containers via evidence or look-and-answer `AnswerSheet` rebuild.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageDraw

from field import Bump, Stage, Workspace, correction_path
from plus_episode import fetch_video
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmask",
    build_plus="tasks.vu_plus:build_plus",
    skill="vu",
    injector="tools.vu.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 160},
)

KNOWN_COLOURS = (
    "red", "green", "blue", "yellow", "purple", "violet",
    "magenta", "orange", "cyan", "teal", "white", "black", "grey", "gray",
)

APPROACH_OFFSETS = {
    "center": (0.0, 0.0),
    "offset_x+": (0.006, 0.0),
    "offset_y+": (0.0, 0.006),
    "offset_x-": (-0.006, 0.0),
    "offset_y-": (0.0, -0.006),
}


# -----------------------------------------------------------------------------------------------
# Instruction parsing
# -----------------------------------------------------------------------------------------------
def parse_instruction(instruction: str) -> tuple[list[dict], bool]:
    """Parse ordered container pickup requirements from the VideoUnmask instruction."""
    text = (instruction or "").strip().lower()
    body = text.split("then", 1)[1] if "then" in text else text
    clauses = re.split(
        r"(?:,\s*followed by\s*|,\s*and finally\s*|\s+followed by\s+|\s+and finally\s+|,\s*then\s*|;\s*)",
        body,
    )
    reqs = []
    for cl in clauses:
        cl = cl.strip(" .")
        if not cl:
            continue
        found_cols = []
        for c in KNOWN_COLOURS:
            for m in re.finditer(rf"\b{c}\b", cl):
                found_cols.append((m.start(), c))
        found_cols.sort()
        if not found_cols:
            continue
        col = "grey" if found_cols[0][1] == "gray" else found_cols[0][1]
        mode = "all" if re.search(r"\b(all|every)\b", cl) else "one"
        cnt = None
        if mode == "one":
            m_num = re.search(r"\b(two|three|four|2|3|4)\b", cl)
            if m_num:
                word = m_num.group(1)
                cnt = {"two": 2, "three": 3, "four": 4}.get(word) or int(word)
                mode = "count"
        reqs.append({"colour": col, "mode": mode, "count": cnt, "clause": cl})
        for _, c2 in found_cols[1:]:
            c2n = "grey" if c2 == "gray" else c2
            if c2n != col:
                reqs.append({"colour": c2n, "mode": "one", "count": None, "clause": cl})
    if not reqs:
        return [], True
    return reqs, False


# -----------------------------------------------------------------------------------------------
# Multi-view geometry-first video + exec0 analysis
# -----------------------------------------------------------------------------------------------
def _merge_objs(objs_f, objs_w, merge_dist=0.045):
    merged = []
    for lst in (objs_w or [], objs_f or []):
        for o in lst:
            near = [u for u in merged if np.linalg.norm(np.asarray(u.xy) - np.asarray(o.xy)) < merge_dist]
            if near:
                if o.area > near[0].area * 1.15:
                    merged[merged.index(near[0])] = o
                continue
            merged.append(o)
    return merged


def _detect_containers(fr_f, fr_w=None):
    sc_f = pg.detect(fr_f, drop=("tall", "fragment"))
    sc_w = pg.detect(fr_w, drop=("tall", "fragment")) if fr_w is not None else None
    if any(0.048 <= o.top <= 0.118 and o.area > 0.0055 for o in sc_f.objects):
        sc_f = pg.detect(fr_f, drop=("tall", "fragment"), expected_area=0.0035)
    if sc_w is not None and any(0.048 <= o.top <= 0.118 and o.area > 0.0055 for o in sc_w.objects):
        sc_w = pg.detect(fr_w, drop=("tall", "fragment"), expected_area=0.0035)
    f_cands = [o for o in sc_f.objects if 0.048 <= o.top <= 0.118 and o.area * 1e4 >= 6.0]
    w_cands = [o for o in sc_w.objects if 0.048 <= o.top <= 0.118 and o.area * 1e4 >= 6.0] if sc_w else []
    raw_bins = _merge_objs(f_cands, w_cands, merge_dist=0.045)
    large_areas = [o.area * 1e4 for o in raw_bins if o.area * 1e4 >= 14.0]
    area_med = float(np.median(large_areas)) if large_areas else 32.0
    bins = [o for o in raw_bins if o.area * 1e4 >= max(9.0, 0.28 * area_med)]
    bins.sort(key=lambda o: (round(float(o.xy[0]), 2), round(float(o.xy[1]), 2)))
    for i, b in enumerate(bins, start=1):
        b.id = i
    return bins, sc_f, sc_w


def _load_video_frames(ctx, log):
    """Return (list of (fr_front, fr_wrist_or_None, rgb_f, rgb_w), has_wrist)."""
    vid_raw = None
    sim = getattr(ctx.episode, "sim", None)
    if sim is not None:
        try:
            vid_raw, _ = fetch_video(sim, log=log)
        except Exception as exc:  # noqa: BLE001
            log(f"vu: fetch_video for wrist failed ({exc!r}); falling back to demo.npz")
            vid_raw = None
    if vid_raw and len(vid_raw) >= max(1, ctx.video_len - 2):
        frames = []
        for idx, p in enumerate(vid_raw):
            fr_f = (
                pg.Frame(
                    rgb=p["rgb"], depth=p["depth"], extrinsic=p["extrinsic"],
                    q=p["joints"], eef=p["eef"],
                    finger=float(p["finger"] if p["finger"] is not None else 0.04),
                    cam="front", step=idx,
                )
                if p.get("depth") is not None
                else None
            )
            fr_w = None
            if p.get("wrist") is not None and p.get("wrist_depth") is not None and p.get("wrist_extrinsic") is not None:
                fr_w = pg.Frame(
                    rgb=p["wrist"], depth=p["wrist_depth"], extrinsic=p["wrist_extrinsic"],
                    K=p.get("wrist_intrinsics"), q=p["joints"], eef=p["eef"],
                    finger=float(p["finger"] if p["finger"] is not None else 0.04),
                    cam="wrist", step=idx,
                )
            frames.append((fr_f, fr_w, p["rgb"], p.get("wrist")))
        return frames, any(x[1] is not None for x in frames)

    npz = np.load(ctx.dump / "demo.npz")
    rgbs = npz["rgb"]
    depths = npz["depth"]
    eefs = npz["eef"]
    grips = npz["gripper"]
    joints = npz["joints"]
    nv = min(int(ctx.video_len), len(rgbs) - 1) if ctx.video_len else max(0, len(rgbs) - 1)
    ext = np.asarray(ctx.reset["extrinsic"], dtype=float)
    frames = []
    for idx in range(nv):
        fr_f = pg.Frame(
            rgb=rgbs[idx], depth=depths[idx], extrinsic=ext,
            q=joints[idx], eef=eefs[idx], finger=float(grips[idx][0]),
            cam="front", step=idx,
        )
        frames.append((fr_f, None, rgbs[idx], None))
    return frames, False


def analyze_scene(ctx, log):
    """Analyze conditioning video + exec0 to bind cubes to containers."""
    o0 = ctx.episode.obs
    fr_ef = pg.frame_from_obs(o0, "front")
    fr_ew = pg.frame_from_obs(o0, "wrist")
    bins, sc_ef, sc_ew = _detect_containers(fr_ef, fr_ew)
    bin_top_med = float(np.median([b.top for b in bins])) if bins else 0.072
    cube_top_max = min(0.046, max(0.038, bin_top_med - 0.022))

    frames, has_wrist = _load_video_frames(ctx, log)
    nv = len(frames)
    stride = max(1, min(3, nv // 80)) if nv > 0 else 1
    idxs = sorted(set(list(range(0, nv, stride)) + ([nv - 1] if nv > 0 else [])))

    clusters = []
    for t in idxs:
        fr_f, fr_w, _, _ = frames[t]
        sc_f = pg.detect(fr_f, drop=("tall", "fragment")) if fr_f is not None else None
        sc_w = pg.detect(fr_w, drop=("tall", "fragment")) if fr_w is not None else None
        f_cubes = [o for o in sc_f.objects if 0.015 <= o.top <= cube_top_max and o.area * 1e4 >= 3.5] if sc_f else []
        w_cubes = [o for o in sc_w.objects if 0.015 <= o.top <= cube_top_max and o.area * 1e4 >= 3.5] if sc_w else []
        cubes_t = _merge_objs(f_cubes, w_cubes, merge_dist=0.030)
        for o in cubes_t:
            m = [c for c in clusters if np.linalg.norm(c["xy"] - np.asarray(o.xy)) < 0.035]
            obs_item = (t, o.colour["name"], float(o.colour.get("s", 0.0)), float(o.area * 1e4), o.cam)
            if not m:
                clusters.append({"xy": np.array(o.xy, dtype=float), "obs": [obs_item]})
            else:
                m[0]["obs"].append(obs_item)
                m[0]["xy"] = 0.8 * m[0]["xy"] + 0.2 * np.array(o.xy, dtype=float)

    for c in clusters:
        best_obs = max(c["obs"], key=lambda x: x[3])
        if best_obs[1] in ("white", "grey", "black") or best_obs[2] < 0.25:
            t_best, _, _, _, cam_best = best_obs
            fr_f, fr_w, _, _ = frames[t_best]
            fr = fr_w if (cam_best == "wrist" and fr_w is not None) else fr_f
            if fr is not None:
                sc_wb = pg.detect(fr, drop=("tall", "fragment"), white_balance=True)
                near = [
                    o for o in sc_wb.objects
                    if 0.015 <= o.top <= cube_top_max and np.linalg.norm(np.asarray(o.xy) - c["xy"]) < 0.04
                ]
                if near and near[0].colour["name"] not in ("white", "grey", "black"):
                    c["wb_colour"] = near[0].colour["name"]

    bound = {}
    for c in clusters:
        ts = [x[0] for x in c["obs"]]
        max_ar = max(x[3] for x in c["obs"])
        if max_ar < 4.5 or not bins:
            continue
        dists = [float(np.linalg.norm(c["xy"] - np.asarray(b.xy))) for b in bins]
        bi = int(np.argmin(dists))
        if dists[bi] > 0.060:
            continue
        scores = {}
        for _, cname, sat, ar, _ in c["obs"]:
            w = ar * (0.2 if cname in ("white", "grey", "black") else (1.0 + sat))
            scores[cname] = scores.get(cname, 0.0) + w
        best_col = max(scores, key=scores.get)
        if best_col in ("white", "grey", "black") and "wb_colour" in c:
            best_col = c["wb_colour"]
        total_w = sum(scores.values())
        conf = scores[best_col] / max(total_w, 1e-6) if best_col in scores else 0.7
        entry = {
            "bin_idx": bi,
            "bin_id": bins[bi].id,
            "bin_xy": np.asarray(bins[bi].xy, dtype=float),
            "bin_top": float(bins[bi].top),
            "cube_xy": c["xy"],
            "dist": dists[bi],
            "colour": best_col,
            "conf": float(conf),
            "n_obs": len(c["obs"]),
            "t_range": (min(ts), max(ts)),
            "key_t": int(max(c["obs"], key=lambda x: x[3])[0]),
            "wb_colour": c.get("wb_colour"),
        }
        if bi not in bound or entry["n_obs"] > bound[bi]["n_obs"]:
            bound[bi] = entry

    return {
        "bins": bins,
        "bin_top_med": bin_top_med,
        "bound": bound,
        "frames": frames,
        "has_wrist": has_wrist,
        "sc_ef": sc_ef,
        "sc_ew": sc_ew,
    }


# -----------------------------------------------------------------------------------------------
# Evidence visual helpers for model compile / AnswerSheet
# -----------------------------------------------------------------------------------------------
def _write_compile_visuals(ctx, info, reqs, reasons):
    bins = info["bins"]
    o0 = ctx.episode.obs
    im_f = Image.fromarray(np.asarray(o0.rgb, dtype=np.uint8)).resize((512, 512), Image.NEAREST)
    im_w = (
        Image.fromarray(np.asarray(o0.wrist, dtype=np.uint8)).resize((512, 512), Image.NEAREST)
        if o0.wrist is not None
        else Image.new("RGB", (512, 512), "black")
    )
    for im, ext, K in [
        (im_f, o0.extrinsic, pg.K_DEFAULT),
        (im_w, o0.wrist_extrinsic, o0.wrist_K if o0.wrist_K is not None else pg.K_DEFAULT),
    ]:
        if ext is None:
            continue
        d = ImageDraw.Draw(im)
        for b in bins:
            uv = pg.project(np.array([[b.xy[0], b.xy[1], b.top * 0.6]]), ext, K)[0]
            u, v = int(round(uv[0] * 2)), int(round(uv[1] * 2))
            if 0 <= u < 512 and 0 <= v < 512:
                d.rectangle([u - 14, v - 14, u + 14, v + 14], outline=(255, 255, 0), width=2)
                d.rectangle([u + 12, max(0, v - 14), u + 32, max(0, v - 14) + 14], fill=(0, 0, 0))
                d.text((u + 14, max(0, v - 12)), str(b.id), fill=(255, 255, 0))
    cand_img = Image.new("RGB", (1024, 512))
    cand_img.paste(im_f, (0, 0))
    cand_img.paste(im_w, (512, 0))
    cand_img.save(ctx.dump / "vu_candidates.png")

    frames = info["frames"]
    key_ts = sorted(set(e["key_t"] for e in info["bound"].values()))
    if not key_ts and frames:
        key_ts = np.unique(np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)).tolist()
    key_ts = key_ts[:12]
    tiles = []
    for t in key_ts:
        _, _, rgb_f, rgb_w = frames[t]
        pf = Image.fromarray(np.asarray(rgb_f, dtype=np.uint8))
        pw = Image.fromarray(np.asarray(rgb_w, dtype=np.uint8)) if rgb_w is not None else Image.new("RGB", (256, 256), "black")
        pair = Image.new("RGB", (512, 256))
        pair.paste(pf, (0, 0))
        pair.paste(pw, (256, 0))
        d = ImageDraw.Draw(pair)
        d.rectangle([0, 0, 90, 14], fill=(0, 0, 0))
        d.text((2, 1), f"t={t} F|W", fill=(255, 255, 0))
        tiles.append(pair)
    if tiles:
        cols = 2
        rows = (len(tiles) + cols - 1) // cols
        kf = Image.new("RGB", (cols * 512, rows * 256), "black")
        for idx, im in enumerate(tiles):
            kf.paste(im, ((idx % cols) * 512, (idx // cols) * 256))
        kf.save(ctx.dump / "vu_keyframes.png")

    lines = [f"Uncertainty reasons: {reasons}", f"Parsed requirements: {reqs}", "", "Candidates (vu_candidates.png):"]
    for b in bins:
        b_info = info["bound"].get(b.id - 1)
        desc = f"cube={b_info['colour']} (conf={b_info['conf']:.2f}, t={b_info['t_range']})" if b_info else "no cube observed"
        lines.append(f"  id={b.id} xy=({b.xy[0]:.3f}, {b.xy[1]:.3f}) top={b.top:.3f} -> {desc}")
    (ctx.dump / "vu_hint.txt").write_text("\n".join(lines) + "\n")


# -----------------------------------------------------------------------------------------------
# Premise: fast ROI depth check for target container presence
# -----------------------------------------------------------------------------------------------
class TargetContainerPresent(Premise):
    name = "target_still_there"
    cost = 0
    stale_after = None

    def __init__(self, get_target, get_bins):
        self.get_target = get_target
        self.get_bins = get_bins

    def _roi_visible_present(self, o, xy, top):
        if np.linalg.norm(np.asarray(o.p[:2]) - xy) < 0.095:
            return None, "gripper over target"
        for cam, depth, ext, K in [
            ("front", o.depth, o.extrinsic, pg.K_DEFAULT),
            ("wrist", o.wrist_depth, o.wrist_extrinsic, o.wrist_K if o.wrist_K is not None else pg.K_DEFAULT),
        ]:
            if depth is None or ext is None:
                continue
            pts = np.array([[xy[0], xy[1], top * 0.5]])
            uv = pg.project(pts, ext, K)[0]
            u, v = int(round(uv[0])), int(round(uv[1]))
            h, w = depth.shape[:2]
            if not (4 <= u < w - 4 and 4 <= v < h - 4):
                continue
            patch_d = np.asarray(depth[v - 3:v + 4, u - 3:u + 4], dtype=float).squeeze()
            valid = patch_d > 0
            if not np.any(valid):
                continue
            yy, xx = np.mgrid[v - 3:v + 4, u - 3:u + 4]
            d_m = patch_d[valid] / 1000.0
            cam_pts = np.stack([
                (xx[valid] - K[0, 2]) / K[0, 0] * d_m,
                (yy[valid] - K[1, 2]) / K[1, 1] * d_m,
                d_m,
            ], axis=-1)
            w_pts = (cam_pts - ext[:, 3]) @ ext[:, :3]
            z_max = float(np.max(w_pts[:, 2]))
            xy_dist = float(np.min(np.linalg.norm(w_pts[:, :2] - xy, axis=1)))
            if xy_dist > 0.055 and z_max > 0.115:
                continue
            if xy_dist <= 0.055:
                if z_max >= max(0.036, top * 0.50):
                    return True, f"{cam} ok (z={z_max:.3f})"
                if z_max < 0.020:
                    return False, f"{cam} empty (z={z_max:.3f})"
        return None, "occluded or out of view"

    def check(self, o, step: int) -> Check:
        info = self.get_target()
        if info is None or info.get("holding", False) or info.get("done", False):
            return Check(OK)
        xy = np.asarray(info["xy"], dtype=float)
        top = float(info.get("top", 0.072))
        seen, why = self._roi_visible_present(o, xy, top)
        if seen is None:
            return Check(UNKNOWN, why)
        return Check(OK, why) if seen else Check(BROKEN, why)

    def resolve(self, window):
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        info = self.get_target()
        if info is None:
            return None
        xy = np.asarray(info["xy"], dtype=float)
        bins, _, _ = _detect_containers(pg.frame_from_obs(o_last, "front"), pg.frame_from_obs(o_last, "wrist"))
        other_xys = [np.asarray(b["xy"], dtype=float) for b in self.get_bins() if b["idx"] != info["bin_idx"]]
        bin_xys = [np.asarray(b.xy, dtype=float) for b in bins]
        other_missing = [ox for ox in other_xys if all(float(np.linalg.norm(bxy - ox)) > 0.055 for bxy in bin_xys)]
        if other_missing:
            # Multiple containers displaced at once: do not guess by proximity; escalate to model rebuild
            return None
        unmatched = [bxy for bxy in bin_xys if all(float(np.linalg.norm(bxy - ox)) > 0.050 for ox in other_xys)]
        near_cands = [(float(np.linalg.norm(bxy - xy)), bxy) for bxy in unmatched if float(np.linalg.norm(bxy - xy)) < 0.12]
        if near_cands:
            near_cands.sort(key=lambda x: x[0])
            return Resolution(True, near_cands[0][1].tolist(), "evidence:reacquired_container")
        if len(unmatched) == 1:
            return Resolution(True, unmatched[0].tolist(), "evidence:unique_displaced_container")
        return None

    def best_guess(self, window):
        info = self.get_target()
        xy = [0.0, 0.0] if info is None else np.asarray(info["xy"], dtype=float).tolist()
        return Resolution(True, xy, "best_guess:stay", uncertain=True)


# -----------------------------------------------------------------------------------------------
# Task Field
# -----------------------------------------------------------------------------------------------
class VideoUnmaskField:
    def __init__(self, ctx, bins, plan, bin_top_med, frames_info, initial_reasons=()):
        self.ctx = ctx
        self.log = ctx.log
        self.bins = [{"idx": i, "id": b.id, "xy": np.asarray(b.xy, dtype=float), "top": float(b.top)}
                     for i, b in enumerate(bins)]
        self.plan = list(plan)
        self.bin_top_med = float(bin_top_med)
        self.frames_info = frames_info
        self.initial_reasons = list(initial_reasons)

        self.target_pos = 0
        self.phase = "approach"
        self.phase_steps = 0
        self.hover_steps = 0
        self.empty_close_steps = 0
        self.grasp_hold_steps = 0
        self.lift_hold_steps = 0
        self.lift_open_steps = 0
        self.approach_mode = "center"
        self.pregrasp_deep = False
        self.need_reperceive = False
        self._changed = True

        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self.sheet = asr.AnswerSheet(
            max_calls=max(0, ctx.max_calls),
            max_seconds=300, timeout=110, cache_dir=ctx.out / "looks", log=self.log,
        )
        self.monitor = PremiseMonitor(
            [TargetContainerPresent(self._current_target_info, lambda: self.bins)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            quiet=6,
            quiet_max=45,
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=self.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def _record_sheet_call(self, kind: str, ans):
        if ans is not None and not ans.cached:
            self.ctx.calls.append({
                "kind": kind,
                "wall_s": round(float(ans.latency), 1),
                "answer": {"ok": ans.ok, "ids": ans.ids, "confidence": ans.confidence, "reason": ans.reason},
                "usage": ans.usage,
            })

    def _current_item(self):
        if self.target_pos >= len(self.plan):
            return None
        return self.plan[self.target_pos]

    def _current_target_info(self):
        item = self._current_item()
        if item is None or self.phase == "done":
            return {"done": True}
        b = self.bins[item["bin_idx"]]
        return {
            "bin_idx": b["idx"],
            "xy": b["xy"],
            "top": b["top"],
            "colour": item["colour"],
            "holding": self.phase in ("raise", "putdown", "lower", "release", "retreat"),
            "done": False,
        }

    def _fresh_bumps(self, target_idx: int) -> list[Bump]:
        bumps = []
        for b in self.bins:
            if b["idx"] == target_idx:
                continue
            bx, by = b["xy"]
            btop = b["top"]
            bumps.append(Bump(
                name=f"bin_{b['id']}",
                centre=np.array([bx, by, btop * 0.5], dtype=float),
                half=np.array([0.048, 0.048, max(0.065, btop)], dtype=float),
                weight=1.0,
            ))
        return bumps

    def _build_stage(self) -> Stage:
        item = self._current_item()
        if item is None or self.phase == "done":
            p = np.array([0.0, 0.0, 0.22], dtype=float)
            return Stage("done", p, [0.02, 0.02, 0.02], Workspace(p, 0.08, 0.30), [],
                         prompt="pick up the container", gripper=1.0)
        b = self.bins[item["bin_idx"]]
        tx, ty = float(b["xy"][0]), float(b["xy"][1])
        ox, oy = APPROACH_OFFSETS.get(self.approach_mode, (0.0, 0.0))
        btop = float(b["top"])
        col = item["colour"]
        bumps = self._fresh_bumps(b["idx"])
        pick_prompt = f"pick up the container that hides the {col} cube" if col else "pick up the container"

        if self.phase == "approach":
            goal = np.array([tx, ty, btop + 0.075], dtype=float)
            return Stage(f"approach_{self.target_pos}", goal, [0.015, 0.015, 0.015],
                         Workspace(goal, radius=0.040, z_max=0.22), bumps,
                         prompt=pick_prompt, gripper=1.0, transit_z=0.25)
        if self.phase == "grasp":
            goal = np.array([tx + ox, ty + oy, max(0.054, btop - 0.010)], dtype=float)
            return Stage(f"grasp_{self.target_pos}", goal, [0.014, 0.014, 0.014],
                         Workspace(goal, radius=0.048, z_max=btop + 0.065, guard=0.15), bumps,
                         prompt=pick_prompt, gripper=None, transit_z=0.25)
        if self.phase == "lift":
            goal = np.array([tx, ty, btop + 0.130], dtype=float)
            return Stage(f"lift_{self.target_pos}", goal, [0.020, 0.020, 0.020],
                         Workspace(goal, radius=0.068, z_max=0.24, guard=0.15), bumps,
                         prompt=pick_prompt, gripper=None, transit_z=0.25)
        if self.phase == "raise":
            goal = np.array([tx, ty, btop + 0.130], dtype=float)
            return Stage(f"raise_{self.target_pos}", goal, [0.015, 0.015, 0.015],
                         Workspace(goal, radius=0.0, z_max=0.0), bumps,
                         prompt=pick_prompt, gripper=-1.0, transit_z=0.25)
        if self.phase == "pregrasp":
            gz = max(0.054, btop - 0.009) if self.pregrasp_deep else (btop + 0.025)
            goal = np.array([tx + ox, ty + oy, gz], dtype=float)
            return Stage(f"pregrasp_{self.target_pos}", goal, [0.008, 0.008, 0.008],
                         Workspace(goal, radius=0.0, z_max=0.0), bumps,
                         prompt=pick_prompt, gripper=1.0, transit_z=0.25)
        if self.phase == "reopen":
            goal = np.array([tx, ty, btop + 0.065], dtype=float)
            return Stage(f"reopen_{self.target_pos}", goal, [0.012, 0.012, 0.012],
                         Workspace(goal, radius=0.0, z_max=0.0), bumps,
                         prompt=pick_prompt, gripper=1.0, transit_z=0.25)
        if self.phase == "putdown":
            goal = np.array([tx, ty, max(0.060, btop - 0.002)], dtype=float)
            return Stage(f"putdown_{self.target_pos}", goal, [0.018, 0.018, 0.018],
                         Workspace(goal, radius=0.065, z_max=0.24, guard=0.15), bumps,
                         prompt="put down the container", gripper=None, transit_z=0.25)
        if self.phase == "lower":
            goal = np.array([tx, ty, max(0.058, btop - 0.003)], dtype=float)
            return Stage(f"lower_{self.target_pos}", goal, [0.010, 0.010, 0.010],
                         Workspace(goal, radius=0.0, z_max=0.0), bumps,
                         prompt="put down the container", gripper=-1.0, transit_z=0.25)
        if self.phase == "release":
            goal = np.array([tx, ty, max(0.058, btop - 0.003)], dtype=float)
            return Stage(f"release_{self.target_pos}", goal, [0.010, 0.010, 0.010],
                         Workspace(goal, radius=0.0, z_max=0.0), bumps,
                         prompt="put down the container", gripper=1.0, transit_z=0.25)
        if self.phase == "retreat":
            goal = np.array([tx, ty, btop + 0.135], dtype=float)
            return Stage(f"retreat_{self.target_pos}", goal, [0.015, 0.015, 0.015],
                         Workspace(goal, radius=0.0, z_max=0.0), bumps,
                         prompt="put down the container", gripper=1.0, transit_z=0.25)
        return self._stage

    def _set_phase(self, new_phase: str):
        self.phase = new_phase
        self.phase_steps = 0
        self.hover_steps = 0
        self.empty_close_steps = 0
        self.grasp_hold_steps = 0
        self.lift_hold_steps = 0
        self.lift_open_steps = 0
        self._stage = self._build_stage()
        self._changed = True

    def _rebuild(self, window, info):
        _, o_last = window.frames[-1]
        item = self._current_item()
        col = item["colour"] if item else "target"
        sc_f = pg.detect(pg.frame_from_obs(o_last, "front"), drop=("tall", "fragment"))
        cands = [o for o in sc_f.objects if 0.048 <= o.top <= 0.118 and o.area * 1e4 >= 8.0]
        if cands and len(self.ctx.calls) < self.ctx.max_calls:
            _, o_first = window.frames[0]
            keys = [("before move", o_first.rgb)]
            if self.frames_info and self.frames_info.get("frames"):
                key_t = self.frames_info["bound"].get(item["bin_idx"], {}).get("key_t") if item else None
                if key_t is not None and 0 <= key_t < len(self.frames_info["frames"]):
                    keys.insert(0, ("when cube was visible", self.frames_info["frames"][key_t][2]))
            q = (f"The target container hiding the {col} cube moved from its earlier spot. "
                 f"Which numbered container in the current frame is it?")
            ans = self.sheet.ask(q, cands, o_last.rgb, keys=keys, mark_keys=False, n_answers=1, blends=0, crops=0)
            self._record_sheet_call("rebuild_sheet", ans)
            if ans.ok and ans.confidence != "low" and ans.ids:
                picked = next((c for c in cands if c.id == ans.ids[0]), None)
                if picked is not None:
                    return {"target_still_there": Resolution(True, np.asarray(picked.xy, dtype=float).tolist(), "model")}

        text = f"Remembered target colour: {col}. Broken: {info.get('broken')}. Reasons: {info.get('why')}."
        ans, regions = self.ctx.rebuild(window.frames, text, subdir="rebuild")
        if not ans or not ans.get("confident", False):
            return None
        rid = ans.get("target_region")
        reg = next((r for r in regions if r["id"] == rid), None)
        if reg is None:
            return None
        new_xy = np.asarray(reg["centre"][:2], dtype=float)
        bins, _, _ = _detect_containers(pg.frame_from_obs(o_last, "front"), pg.frame_from_obs(o_last, "wrist"))
        if bins:
            nearest = min(bins, key=lambda b: float(np.linalg.norm(np.asarray(b.xy) - new_xy)))
            if np.linalg.norm(np.asarray(nearest.xy) - new_xy) < 0.08:
                new_xy = np.asarray(nearest.xy, dtype=float)
        return {"target_still_there": Resolution(True, new_xy.tolist(), "model")}

    def _on_resolved(self, name, res):
        item = self._current_item()
        if item is not None and res.value is not None:
            self.bins[item["bin_idx"]]["xy"] = np.asarray(res.value, dtype=float)
            self.approach_mode = "center"
            self._stage = self._build_stage()
            self._changed = True
            self.log(f"vu: premise {name} resolved -> {res.how} xy={res.value}")

    # ---- runtime interface
    def stage(self):
        return self._stage

    def stage_changed(self):
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        if self.phase not in ("pregrasp", "raise", "reopen", "lower", "release", "retreat"):
            return None
        pts, _ = correction_path(self._stage, o.p, 16, max_step=0.012, budget=0.22)
        grip = -1.0 if self.phase in ("raise", "lower") else 1.0
        return {"name": self.phase, "points": pts, "grippers": [grip] * len(pts)}

    def gripper(self, o, cmd):
        if self.phase in ("approach", "pregrasp", "reopen", "release", "retreat"):
            return 1.0
        if self.phase in ("raise", "lower", "lift"):
            return -1.0
        if self.phase == "putdown" and self.phase_steps > 20 and o.p[2] <= self._current_target_info()["top"] + 0.015:
            return 1.0
        return cmd

    def update(self, o):
        ev = []
        self.monitor.update(o, o.step)
        self.phase_steps += 1
        item = self._current_item()
        if item is None or self.phase == "done":
            return ev

        b = self.bins[item["bin_idx"]]
        tx, ty = float(b["xy"][0]), float(b["xy"][1])
        btop = float(b["top"])
        d_xy = float(np.linalg.norm(o.p[:2] - np.array([tx, ty])))
        is_last = (self.target_pos == len(self.plan) - 1)

        if self.phase == "approach":
            if d_xy < 0.025 and o.p[2] < btop + 0.115 and not self.monitor.hold:
                self._set_phase("grasp")
                ev.append(f"approach_{self.target_pos} -> grasp")
            elif self.phase_steps > 80 and not self.monitor.hold:
                self.pregrasp_deep = False
                self._set_phase("pregrasp")
                ev.append(f"approach_{self.target_pos} timeout -> pregrasp")

        elif self.phase == "grasp":
            holding = (0.006 <= o.finger <= 0.032)
            if holding and o.p[2] < btop + 0.045:
                self.grasp_hold_steps += 1
                if self.grasp_hold_steps >= 3:
                    self._set_phase("lift")
                    ev.append(f"grasp_{self.target_pos} holding -> lift")
                    return ev
            else:
                self.grasp_hold_steps = 0

            if o.finger > 0.032 and o.p[2] > btop + 0.012:
                self.hover_steps += 1
            else:
                self.hover_steps = 0

            if o.finger < 0.007:
                self.empty_close_steps += 1
            else:
                self.empty_close_steps = 0

            if self.empty_close_steps >= 4 or self.hover_steps >= 40:
                is_empty = self.empty_close_steps >= 4
                why = "empty close" if is_empty else "hover without descent"
                act = self.fc.fail(b["id"], approach=self.approach_mode, why=why)
                self.approach_mode = self.fc.next_approach(b["id"], list(APPROACH_OFFSETS.keys()))
                self.pregrasp_deep = (not is_empty)
                self.need_reperceive = (act in ("reperceive", "give_up"))
                self._set_phase("reopen" if is_empty else "pregrasp")
                ev.append(f"grasp_{self.target_pos} {why} -> {self.phase}")

        elif self.phase == "lift":
            holding = (0.006 <= o.finger <= 0.032)
            if holding and o.p[2] >= btop + 0.120:
                if is_last:
                    self._set_phase("done")
                    ev.append(f"lift_{self.target_pos} final -> done")
                else:
                    self._set_phase("putdown")
                    ev.append(f"lift_{self.target_pos} -> putdown")
                return ev
            if holding and o.p[2] >= btop + 0.105:
                self.lift_hold_steps += 1
                if self.lift_hold_steps >= 10:
                    if is_last:
                        self._set_phase("done")
                        ev.append(f"lift_{self.target_pos} final -> done")
                    else:
                        self._set_phase("putdown")
                        ev.append(f"lift_{self.target_pos} -> putdown")
                    return ev
            else:
                self.lift_hold_steps = 0

            if o.finger < 0.007:
                self.empty_close_steps += 1
                if self.empty_close_steps >= 4:
                    self.fc.fail(b["id"], approach=self.approach_mode, why="empty close in lift")
                    self.approach_mode = self.fc.next_approach(b["id"], list(APPROACH_OFFSETS.keys()))
                    self._set_phase("reopen")
                    ev.append(f"lift_{self.target_pos} empty close -> reopen")
            elif o.finger > 0.034:
                self.lift_open_steps += 1
                if self.lift_open_steps >= 4:
                    self.fc.fail(b["id"], approach=self.approach_mode, why="lost grasp")
                    self.approach_mode = self.fc.next_approach(b["id"], list(APPROACH_OFFSETS.keys()))
                    self._set_phase("pregrasp")
                    ev.append(f"lift_{self.target_pos} lost -> pregrasp")
            elif self.phase_steps > 55:
                if holding:
                    self._set_phase("raise")
                    ev.append(f"lift_{self.target_pos} stall -> raise")
                else:
                    self.fc.fail(b["id"], approach=self.approach_mode, why="lift stall")
                    self.approach_mode = self.fc.next_approach(b["id"], list(APPROACH_OFFSETS.keys()))
                    self._set_phase("pregrasp")
                    ev.append(f"lift_{self.target_pos} stall -> pregrasp")
            else:
                self.lift_open_steps = 0

        elif self.phase == "raise":
            holding = (0.006 <= o.finger <= 0.032)
            if holding and (o.p[2] >= btop + 0.120 or self.phase_steps >= 18):
                if is_last:
                    self._set_phase("done")
                    ev.append(f"raise_{self.target_pos} final -> done")
                else:
                    self._set_phase("putdown")
                    ev.append(f"raise_{self.target_pos} -> putdown")
                return ev
            if o.finger < 0.007:
                self.empty_close_steps += 1
                if self.empty_close_steps >= 4:
                    self.fc.fail(b["id"], approach=self.approach_mode, why="empty close in raise")
                    self.approach_mode = self.fc.next_approach(b["id"], list(APPROACH_OFFSETS.keys()))
                    self._set_phase("reopen")
                    ev.append(f"raise_{self.target_pos} empty close -> reopen")
            elif o.finger > 0.034:
                self.lift_open_steps += 1
                if self.lift_open_steps >= 4:
                    self.fc.fail(b["id"], approach=self.approach_mode, why="lost grasp in raise")
                    self.approach_mode = self.fc.next_approach(b["id"], list(APPROACH_OFFSETS.keys()))
                    self._set_phase("pregrasp")
                    ev.append(f"raise_{self.target_pos} lost -> pregrasp")

        elif self.phase == "pregrasp":
            ox, oy = APPROACH_OFFSETS.get(self.approach_mode, (0.0, 0.0))
            d_off = float(np.linalg.norm(o.p[:2] - np.array([tx + ox, ty + oy])))
            z_ok = (o.p[2] <= btop - 0.004) if self.pregrasp_deep else (o.p[2] <= btop + 0.038)
            if (d_off < 0.010 and z_ok) or self.phase_steps >= 45:
                self._set_phase("grasp")
                ev.append(f"pregrasp_{self.target_pos} -> grasp")

        elif self.phase == "reopen":
            if (o.finger > 0.032 and o.p[2] >= btop + 0.045) or self.phase_steps >= 20:
                if self.need_reperceive:
                    self.need_reperceive = False
                    bins_now, _, _ = _detect_containers(pg.frame_from_obs(o, "front"), pg.frame_from_obs(o, "wrist"))
                    if bins_now:
                        other_xys = [ob["xy"] for ob in self.bins if ob["idx"] != b["idx"]]
                        unmatched = [
                            bn for bn in bins_now
                            if all(np.linalg.norm(np.asarray(bn.xy) - ox) > 0.050 for ox in other_xys)
                        ]
                        near = [bn for bn in unmatched if np.linalg.norm(np.asarray(bn.xy) - b["xy"]) < 0.08]
                        if near:
                            best = min(near, key=lambda bn: float(np.linalg.norm(np.asarray(bn.xy) - b["xy"])))
                            b["xy"] = np.asarray(best.xy, dtype=float)
                            b["top"] = float(best.top)
                            ev.append(f"reperceive near -> {b['xy'].round(3).tolist()}")
                        elif len(unmatched) == 1 and float(np.linalg.norm(np.asarray(unmatched[0].xy) - b["xy"])) < 0.08:
                            b["xy"] = np.asarray(unmatched[0].xy, dtype=float)
                            b["top"] = float(unmatched[0].top)
                            self.approach_mode = "center"
                            ev.append(f"reperceive unique container -> {b['xy'].round(3).tolist()}")
                self._set_phase("pregrasp")
                ev.append(f"reopen_{self.target_pos} -> pregrasp")

        elif self.phase == "putdown":
            if o.p[2] <= btop + 0.018 and o.finger >= 0.029:
                self._set_phase("retreat")
                ev.append(f"putdown_{self.target_pos} released -> retreat")
            elif self.phase_steps >= 25 and o.p[2] <= btop + 0.015:
                self._set_phase("release")
                ev.append(f"putdown_{self.target_pos} settled -> release")
            elif self.phase_steps >= 45:
                self._set_phase("lower")
                ev.append(f"putdown_{self.target_pos} hover -> lower")

        elif self.phase == "lower":
            if o.p[2] <= btop + 0.002 or self.phase_steps >= 28:
                self._set_phase("release")
                ev.append(f"lower_{self.target_pos} -> release")

        elif self.phase == "release":
            if (o.finger >= 0.029 and self.phase_steps >= 3) or self.phase_steps >= 15:
                self._set_phase("retreat")
                ev.append(f"release_{self.target_pos} -> retreat")

        elif self.phase == "retreat":
            if o.p[2] >= btop + 0.100 or self.phase_steps >= 25:
                bins_now, _, _ = _detect_containers(pg.frame_from_obs(o, "front"), pg.frame_from_obs(o, "wrist"))
                if bins_now:
                    nearest = min(bins_now, key=lambda bn: float(np.linalg.norm(np.asarray(bn.xy) - b["xy"])))
                    if np.linalg.norm(np.asarray(nearest.xy) - b["xy"]) < 0.08:
                        b["xy"] = np.asarray(nearest.xy, dtype=float)
                self.target_pos += 1
                self.approach_mode = "center"
                if self.target_pos >= len(self.plan):
                    self._set_phase("done")
                    ev.append("all targets complete -> done")
                else:
                    self._set_phase("approach")
                    ev.append(f"retreat -> approach_{self.target_pos}")
        return ev

    def ledger(self):
        return {
            "stage": self._stage.name,
            "target_pos": self.target_pos,
            "plan": [
                {"bin_id": self.bins[p["bin_idx"]]["id"], "colour": p["colour"], "uncertain": p["uncertain"]}
                for p in self.plan
            ],
            "initial_reasons": self.initial_reasons,
            "retry": self.fc.summary(),
            "premises": self.monitor.ledger(),
            "answer_sheet": self.sheet.stats(),
        }


# -----------------------------------------------------------------------------------------------
# build_plus(ctx)
# -----------------------------------------------------------------------------------------------
def _resolve_plan(ctx, info, reqs, parse_uncertain):
    bins = info["bins"]
    bound = info["bound"]
    reasons = []
    if parse_uncertain:
        reasons.append("instruction parse uncertain")
    ok_cnt, why_cnt = ec.count_plausible(len(bins), lo=max(1, len(reqs)), hi=30, what="containers")
    if not ok_cnt:
        reasons.extend(why_cnt)

    def _match_plan():
        plan = []
        used_bins = set()
        r_list = []
        missing_or_ambig = False
        for req in reqs:
            col = req["colour"]
            matches = [
                e for bi, e in sorted(bound.items())
                if ec.same_colour(e["colour"], col) and bi not in used_bins
            ]
            if not matches:
                r_list.append(f"no container bound to {col} cube")
                missing_or_ambig = True
                continue
            if req["mode"] == "one":
                if len(matches) > 1:
                    r_list.append(f"multiple containers ({len(matches)}) bound to {col} for single-target request")
                    missing_or_ambig = True
                best = max(matches, key=lambda e: (e["conf"], e["n_obs"]))
                if best["conf"] < 0.70:
                    r_list.append(f"low colour confidence ({best['conf']:.2f}) for {col}")
                    missing_or_ambig = True
                used_bins.add(best["bin_idx"])
                plan.append({"bin_idx": best["bin_idx"], "colour": col, "uncertain": best["conf"] < 0.70})
            elif req["mode"] == "count":
                k = req["count"] or 1
                matches.sort(key=lambda e: (e["conf"], e["n_obs"]), reverse=True)
                if len(matches) < k:
                    r_list.append(f"only {len(matches)}/{k} containers found for {col}")
                    missing_or_ambig = True
                for m in matches[:k]:
                    used_bins.add(m["bin_idx"])
                    plan.append({"bin_idx": m["bin_idx"], "colour": col, "uncertain": m["conf"] < 0.70})
            else:
                for m in matches:
                    if m["conf"] < 0.70:
                        r_list.append(f"low colour confidence ({m['conf']:.2f}) for {col}")
                        missing_or_ambig = True
                    used_bins.add(m["bin_idx"])
                    plan.append({"bin_idx": m["bin_idx"], "colour": col, "uncertain": m["conf"] < 0.70})
        return plan, r_list, missing_or_ambig

    plan, r_list, missing_or_ambig = _match_plan()
    if missing_or_ambig:
        changed_wb = False
        for bi, e in bound.items():
            if e.get("wb_colour") and e["wb_colour"] != e["colour"]:
                e["colour"] = e["wb_colour"]
                changed_wb = True
        if changed_wb:
            plan, r_list, missing_or_ambig = _match_plan()

    reasons.extend(r_list)
    if not info["has_wrist"] and len(bound) < len(bins) and missing_or_ambig:
        reasons.append("front-only video with unobserved containers")

    if reasons or not plan:
        ctx.log(f"vu: evidence uncertain ({reasons}); calling model compile")
        _write_compile_visuals(ctx, info, reqs, reasons)
        ans = ctx.compile(retries=1) if ctx.skill is not None else None
        if isinstance(ans, dict) and ans.get("confident") and ans.get("target_ids"):
            id_to_idx = {b.id: i for i, b in enumerate(bins)}
            model_plan = []
            for tid in ans["target_ids"]:
                if tid in id_to_idx:
                    bi = id_to_idx[tid]
                    col = bound[bi]["colour"] if bi in bound else ""
                    model_plan.append({"bin_idx": bi, "colour": col, "uncertain": False})
            if model_plan:
                ctx.log(f"vu: compile resolved target_ids={ans['target_ids']}")
                return model_plan, reasons
        ctx.log("vu: compile did not resolve cleanly; keeping best remembered geometry plan")

    if not plan and bins:
        if bound:
            for bi in sorted(bound):
                plan.append({"bin_idx": bi, "colour": bound[bi]["colour"], "uncertain": True})
        else:
            plan.append({"bin_idx": 0, "colour": "", "uncertain": True})
    return plan, reasons


def build_plus(ctx):
    reqs, parse_uncertain = parse_instruction(ctx.instruction)
    info = analyze_scene(ctx, ctx.log)
    ctx.log(
        f"vu: detected {len(info['bins'])} containers (top_med={info['bin_top_med']:.3f}), "
        f"{len(info['bound'])} bound cubes, has_wrist={info['has_wrist']}"
    )
    for bi, e in sorted(info["bound"].items()):
        ctx.log(
            f"  bind bin#{e['bin_id']} ({e['bin_xy'][0]:.3f},{e['bin_xy'][1]:.3f}) <- {e['colour']} "
            f"(conf={e['conf']:.2f}, n={e['n_obs']}, t={e['t_range']})"
        )
    plan, reasons = _resolve_plan(ctx, info, reqs, parse_uncertain)
    return VideoUnmaskField(ctx, info["bins"], plan, info["bin_top_med"], info, initial_reasons=reasons)
