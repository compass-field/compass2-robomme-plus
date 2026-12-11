"""Geometry-first multi-view detection, instruction parsing, and swap tracking for VideoUnmaskSwap."""
from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from tasks import plus_geo as pg
from tasks import evidence_check as ec

COLOURS = (
    "red", "green", "blue", "yellow", "orange", "purple", "violet",
    "magenta", "cyan", "teal", "pink", "white", "black", "grey", "gray", "brown",
)

# Hue sectors refined for orange vs yellow vs red discrimination (degrees)
def hue_colour_name(rgb, achromatic_name=None):
    """Classify saturated cube colours with finer orange/yellow/red boundaries."""
    r, g, b = [float(c) / 255.0 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.18:
        return "black"
    if s < 0.22 or (v < 0.35 and s < 0.35):
        return "white" if v > 0.72 else ("grey" if v > 0.30 else "black")
    deg = h * 360.0
    if deg < 15.0 or deg >= 332.0:
        return "red"
    if deg < 46.0:
        return "orange"
    if deg < 72.0:
        return "yellow"
    if deg < 162.0:
        return "green"
    if deg < 198.0:
        return "cyan"
    if deg < 258.0:
        return "blue"
    if deg < 295.0:
        return "purple"
    return "magenta"


_STRICT_ALIASES = {
    "grey": {"grey", "gray", "silver"}, "gray": {"grey", "gray", "silver"},
    "purple": {"purple", "violet", "magenta"}, "violet": {"violet", "purple"},
    "magenta": {"magenta", "pink", "purple"}, "pink": {"pink", "magenta"},
    "cyan": {"cyan", "teal", "turquoise"}, "teal": {"cyan", "teal", "turquoise"},
}

def colour_matches(target: str, cube: dict) -> tuple[bool, float]:
    """Return (matches, distance_score) checking hue-refined and white-balanced names without red/orange bleed."""
    t = target.lower()
    if t == "gray":
        t = "grey"
    hc = cube.get("hue_colour", "")
    whc = cube.get("wb_hue_colour", "")
    if t == hc and t == whc:
        return True, 0.0
    if t == hc:
        return True, 0.02
    if t == whc:
        return True, 0.05
    rc = cube.get("colour", "")
    wrc = cube.get("wb_colour", "")
    if t in (rc, wrc) and not (t in ("red", "orange", "yellow") and hc in ("red", "orange", "yellow") and t != hc):
        return True, 0.12
    aliases = _STRICT_ALIASES.get(t, set())
    for idx, n in enumerate((hc, whc, rc, wrc)):
        if n in aliases:
            return True, 0.25 + 0.05 * idx
    return False, 1.0


def parse_instruction(instruction: str) -> tuple[list[dict], bool]:
    """Parse VideoUnmaskSwap instruction into ordered [{colour, mode, clause}], plus uncertain flag."""
    txt = str(instruction or "").strip()
    low = txt.lower()
    # Split on clause separators while preserving order
    clauses = re.split(r"[,;]+|\bthen\b|\bfollowed by\b|\band finally\b|\bfinally\b", low)
    reqs = []
    uncertain = False
    ambig_words = ("except", "not ", "neither", "second", "third", "last ", "empty", "two ", "three ")
    if any(w in low for w in ambig_words):
        # Allow "second"/"third" only if not referring to cube selection, flag just in case
        if any(w in low for w in ("except", "not ", "neither", "empty", "two ", "three ")):
            uncertain = True
    for cl in clauses:
        cl = cl.strip()
        if not cl:
            continue
        found = [c for c in COLOURS if re.search(rf"\b{c}\b", cl)]
        if not found:
            continue
        if len(found) > 1:
            uncertain = True
        col = found[0]
        if col == "gray":
            col = "grey"
        is_all = bool(re.search(r"\b(all|every)\b", cl) or re.search(rf"\b{found[0]}\s+cubes\b", cl))
        reqs.append({"colour": col, "mode": "all" if is_all else "one", "clause": cl})
    if not reqs:
        uncertain = True
    return reqs, uncertain


def detect_merged(front_fr, wrist_fr=None, merge_dist: float = 0.045, expected_area: float | None = None,
                  white_balance: bool = False, drop_fragments_ratio: float = 0.35):
    """Multi-view detection preferring larger-area detections when merging front + wrist."""
    sc_f = pg.detect(front_fr, expected_area=expected_area, white_balance=white_balance) if front_fr is not None else None
    sc_w = (pg.detect(wrist_fr, expected_area=expected_area, white_balance=white_balance)
            if (wrist_fr is not None and wrist_fr.depth is not None and wrist_fr.extrinsic is not None) else None)
    scenes = [s for s in (sc_f, sc_w) if s is not None]
    if not scenes:
        return pg.Scene([], [], (0.0, 0.0, 0.0), 0.0, ["no views"], "multi", 0)
    all_objs = []
    for s in scenes:
        for o in s.objects:
            if o.kind in ("object", "large"):
                all_objs.append(o)
    # Sort so larger area comes first (front ties first)
    all_objs.sort(key=lambda o: (o.area, 1 if o.cam == "front" else 0), reverse=True)
    merged = []
    for o in all_objs:
        near = [u for u in merged if np.linalg.norm(np.asarray(u.xy) - np.asarray(o.xy)) < merge_dist]
        if near:
            near[0].extra.setdefault("views", [near[0].cam])
            if o.cam not in near[0].extra["views"]:
                near[0].extra["views"].append(o.cam)
            continue
        o2 = pg.GeoObject(**{**o.__dict__, "extra": dict(o.extra, views=[o.cam])})
        merged.append(o2)
    # Drop tiny clipped edge fragments when normal objects are much larger
    if len(merged) >= 3 and drop_fragments_ratio > 0:
        med_area = float(np.median([o.area for o in merged]))
        if med_area > 0.0018:
            merged = [o for o in merged if o.area >= drop_fragments_ratio * med_area]
    merged.sort(key=lambda o: (round(o.xy[0], 2), o.xy[1]))
    for idx, o in enumerate(merged, start=1):
        o.id = idx
    base = sc_f or sc_w
    warns = []
    for s in scenes:
        warns += [f"{s.cam}: {w}" for w in s.warnings]
    dropped = sum((s.dropped for s in scenes), [])
    return pg.Scene(merged, dropped, base.plane, base.plane_inliers, warns, "multi", base.step,
                    base.labels, base.robot, base.heightmap)


class FastContainerDetector:
    """Fast (~5-8 ms) geometry-first container detector using pre-fitted table plane & cached robot mask."""

    def __init__(self, cell: float = 0.005, x_range=(-0.44, 0.40), y_range=(-0.45, 0.45),
                 h_min: float = 0.030, tall: float = 0.12, expected_area: float | None = None):
        self.cell = cell
        self.x_range = x_range
        self.y_range = y_range
        self.h_min = h_min
        self.tall = tall
        self.expected_area = expected_area
        self.nx = int(round((x_range[1] - x_range[0]) / cell))
        self.ny = int(round((y_range[1] - y_range[0]) / cell))
        self.planes = {}      # cam -> (a, b, c)
        self._rmask_cache = {}  # (cam, q_key) -> mask

    def calibrate_plane(self, fr: pg.Frame):
        if fr is None or fr.depth is None or fr.extrinsic is None:
            return
        world = pg.backproject(fr.depth, fr.extrinsic, fr.K)
        fin = np.all(np.isfinite(world), axis=-1)
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        inside = fin & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
        plane, _, warn = pg.fit_table(world, inside & (world[..., 2] < 0.08), 200)
        if warn is None:
            self.planes[fr.cam] = plane

    def _get_rmask(self, cam: str, world: np.ndarray, fr: pg.Frame) -> np.ndarray:
        if fr.q is None or len(np.asarray(fr.q).ravel()) < 7:
            return np.zeros(world.shape[:2], dtype=bool)
        q_arr = np.asarray(fr.q, dtype=float).ravel()[:7]
        ext_key = tuple(np.round(np.asarray(fr.extrinsic, dtype=float)[:, 3], 3)) if fr.extrinsic is not None else ()
        q_key = (cam, tuple(np.round(q_arr, 3)), ext_key)
        if q_key in self._rmask_cache:
            return self._rmask_cache[q_key]
        m = pg.robot_mask(world, q_arr, fr.eef, fr.finger, 0.015)
        if len(self._rmask_cache) > 24:
            self._rmask_cache.clear()
        self._rmask_cache[q_key] = m
        return m

    def detect_view(self, fr: pg.Frame) -> list[dict]:
        if fr is None or fr.depth is None or fr.extrinsic is None:
            return []
        world = pg.backproject(fr.depth, fr.extrinsic, fr.K)
        fin = np.all(np.isfinite(world), axis=-1)
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        inside = fin & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
        rmask = self._get_rmask(fr.cam, world, fr)
        valid = inside & ~rmask
        plane = self.planes.get(fr.cam)
        if plane is None:
            plane, _, warn = pg.fit_table(world, valid & (world[..., 2] < 0.08), 150)
            if warn is None:
                self.planes[fr.cam] = plane
        h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
        tab = valid & (np.abs(h) < 0.01)
        if tab.sum() > 100:
            r = h[tab]
            sig = 1.4826 * float(np.median(np.abs(r - np.median(r))))
            if sig > 0.0012:
                d_arr = np.asarray(fr.depth, dtype=np.float64).squeeze()
                dm = ndimage.median_filter(np.where(d_arr > 0, d_arr, 0.0), size=3)
                world = pg.backproject(np.where(d_arr > 0, dm, 0.0), fr.extrinsic, fr.K)
                fin = np.all(np.isfinite(world), axis=-1)
                inside = fin & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
                valid = inside & ~rmask
                h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
        vi = np.nonzero(valid)
        if len(vi[0]) < 20:
            return []
        c = self.cell
        ix = np.clip(((world[vi[0], vi[1], 0] - x0) / c).astype(int), 0, self.nx - 1)
        iy = np.clip(((world[vi[0], vi[1], 1] - y0) / c).astype(int), 0, self.ny - 1)
        hmap = np.full((self.nx, self.ny), -1.0)
        np.maximum.at(hmap, (ix, iy), h[vi])
        occ = hmap > self.h_min
        # Fill 1-cell aliasing gaps
        occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)))
        lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
        min_cells = max(4, int(0.0005 / (c * c)))
        out = []
        ea = self.expected_area
        for i in range(1, n + 1):
            m = lab == i
            nc = int(m.sum())
            if nc < min_cells:
                continue
            hs = hmap[m]
            top = float(np.quantile(hs[hs > 0], 0.95)) if (hs > 0).any() else 0.0
            if top > self.tall:
                continue
            area = nc * c * c
            # Split merged touching containers by k-means on cells when blob is oversized
            if ea is not None and area > 1.40 * ea:
                k = max(2, int(round(area / ea)))
                cells = np.argwhere(m)
                xy_c = (cells + 0.5) * c + np.array([x0, y0])
                # Initialize centres along major axis
                cen = xy_c.mean(0)
                cov = np.cov((xy_c - cen).T) + np.eye(2) * 1e-9
                _, evec = np.linalg.eigh(cov)
                proj = (xy_c - cen) @ evec[:, 1]
                qs = np.linspace(0.0, 1.0, k + 2)[1:-1]
                init_c = np.array([xy_c[np.argmin(np.abs(proj - np.quantile(proj, q)))] for q in qs])
                centres = init_c.copy()
                for _ in range(6):
                    d = np.linalg.norm(xy_c[:, None, :] - centres[None, :, :], axis=2)
                    a = np.argmin(d, axis=1)
                    for j in range(k):
                        if (a == j).any():
                            centres[j] = xy_c[a == j].mean(0)
                for j in range(k):
                    sub = xy_c[a == j]
                    if len(sub) >= min_cells:
                        out.append({"xy": sub.mean(0), "area": len(sub) * c * c, "top": top, "cam": fr.cam})
            else:
                cells = np.argwhere(m)
                xy_c = (cells + 0.5) * c + np.array([x0, y0])
                out.append({"xy": xy_c.mean(0), "area": area, "top": top, "cam": fr.cam})
        return out

    def detect(self, front_fr: pg.Frame, wrist_fr: pg.Frame | None = None, merge_dist: float = 0.045) -> list[dict]:
        objs = self.detect_view(front_fr)
        if wrist_fr is not None and wrist_fr.depth is not None and wrist_fr.extrinsic is not None:
            objs.extend(self.detect_view(wrist_fr))
        objs.sort(key=lambda o: (o["area"], 1 if o["cam"] == "front" else 0), reverse=True)
        merged = []
        for o in objs:
            if any(np.linalg.norm(o["xy"] - u["xy"]) < merge_dist for u in merged):
                continue
            merged.append(o)
        if len(merged) >= 3:
            med_a = float(np.median([o["area"] for o in merged]))
            if med_a > 0.0018:
                merged = [o for o in merged if o["area"] >= 0.35 * med_a]
        return merged


class ContainerTracker:
    """Continuous xy + velocity tracker for identical containers through swaps and execution."""

    def __init__(self, gate: float = 0.055, gate_grow: float = 0.008, gate_max: float = 0.12):
        self.gate = gate
        self.gate_grow = gate_grow
        self.gate_max = gate_max
        self.tracks = {}   # tid -> dict
        self.events = []
        self.merges = []
        self.close_crossings = []  # (frame_idx, tid_a, tid_b)
        self.frames = 0
        self.last_src_idx = None

    def init_from_containers(self, containers: list[dict], cube_bindings: dict[int, dict], step: int = 0):
        """Initialize tracks at cover frame with bound cube info."""
        self.tracks = {}
        for idx, c in enumerate(containers, start=1):
            cube = cube_bindings.get(idx)
            self.tracks[idx] = {
                "id": idx,
                "xy": np.asarray(c["xy"], dtype=float).copy(),
                "vel": np.zeros(2, dtype=float),
                "miss": 0,
                "seen": 1,
                "last": step,
                "area": float(c["area"]),
                "cube": cube,   # dict or None (empty container)
                "ambiguous_with": set(),
                "picked": False,
            }
        self.frames = 1
        self.last_src_idx = step

    def step(self, detections: list[dict], src_idx: int, mask_near_xy: np.ndarray | None = None,
             mask_radius: float = 0.085, expect_static: bool = False) -> dict:
        """Update tracks with detections from one frame."""
        self.frames += 1
        dt = 1.0 if self.last_src_idx is None else max(1.0, float(src_idx - self.last_src_idx))
        dt = min(dt, 6.0)
        self.last_src_idx = src_idx
        tids = sorted(self.tracks.keys())
        if not tids:
            return {}
        # Predict positions
        preds = {}
        for tid in tids:
            tr = self.tracks[tid]
            if expect_static:
                preds[tid] = tr["xy"].copy()
            else:
                preds[tid] = tr["xy"] + tr["vel"] * dt

        if not detections:
            for tid in tids:
                tr = self.tracks[tid]
                tr["xy"] = preds[tid]
                tr["vel"] *= 0.7
                tr["miss"] += 1
            return {}

        P = np.array([preds[tid] for tid in tids])
        D = np.array([d["xy"] for d in detections])
        C = np.linalg.norm(P[:, None, :] - D[None, :, :], axis=2)

        # Check close pairs competing for fewer detections -> coast to avoid snapping both to midpoint
        r_idx, c_idx = linear_sum_assignment(C)
        used_t, used_d = set(), set()
        out = {}
        for a, b in zip(r_idx, c_idx):
            tid = tids[a]
            tr = self.tracks[tid]
            g = min(self.gate + self.gate_grow * tr["miss"], self.gate_max) * max(1.0, 0.7 * dt if dt > 1 else 1.0)
            if expect_static:
                g = min(g, 0.048)
                if mask_near_xy is not None and np.linalg.norm(tr["xy"] - mask_near_xy[:2]) < mask_radius:
                    g = min(g, 0.032)
            if C[a, b] <= g:
                # Check if another unseen/rival track is also close to detection b
                rivals = [tids[k] for k in range(len(tids)) if k != a and C[k, b] < 0.055]
                if rivals and not expect_static:
                    self.close_crossings.append((src_idx, tid, rivals[0]))
                    # Hard merge only if detection count dropped and rival got nothing
                    if len(detections) < len(tids) and any(tids[k] not in [tids[aa] for aa, bb in zip(r_idx, c_idx) if C[aa, bb] <= g] for k in range(len(tids)) if tids[k] in rivals):
                        self.merges.append((src_idx, [tid] + rivals))
                        tr["ambiguous_with"].update(rivals)
                        for rv in rivals:
                            self.tracks[rv]["ambiguous_with"].add(tid)
                new_xy = np.asarray(D[b], dtype=float)
                inst_vel = (new_xy - tr["xy"]) / max(1.0, (tr["miss"] + 1) * (dt if tr["miss"] == 0 else 1.0))
                if expect_static:
                    tr["vel"] = np.zeros(2, dtype=float)
                else:
                    tr["vel"] = 0.55 * tr["vel"] + 0.45 * inst_vel
                tr["xy"] = new_xy
                tr["miss"] = 0
                tr["seen"] += 1
                tr["last"] = src_idx
                used_t.add(a)
                used_d.add(b)
                out[tid] = detections[b]

        for a, tid in enumerate(tids):
            if a not in used_t:
                tr = self.tracks[tid]
                if mask_near_xy is not None and np.linalg.norm(tr["xy"] - mask_near_xy[:2]) < mask_radius:
                    # Occluded by robot arm: hold position without counting as lost/moving
                    tr["vel"] = np.zeros(2, dtype=float)
                else:
                    if not expect_static and tr["miss"] < 6:
                        tr["xy"] = preds[tid]
                    tr["vel"] *= 0.65
                    tr["miss"] += 1
        return out

    def health(self, target_ids=None) -> dict:
        lost = [tid for tid, tr in self.tracks.items() if tr["miss"] >= 20]
        unseen = {tid: tr["miss"] for tid, tr in self.tracks.items() if tr["miss"] > 0}
        t_merges = 0
        if target_ids is not None:
            tset = set(target_ids)
            t_merges = sum(1 for _, m in self.merges if any(tid in tset for tid in m))
        else:
            t_merges = len(self.merges)
        return {
            "started": bool(self.tracks),
            "frames": self.frames,
            "tracks": len(self.tracks),
            "births_after_start": 0,
            "merges": t_merges,
            "all_merges": len(self.merges),
            "lost": lost,
            "unseen": unseen,
        }


def _to_frame(pkt: dict, cam: str = "front", step: int = 0) -> pg.Frame | None:
    if cam == "front":
        if pkt.get("depth") is None:
            return None
        return pg.Frame(
            rgb=pkt.get("rgb"), depth=pkt.get("depth"), extrinsic=pkt.get("extrinsic"),
            K=pkt.get("intrinsics"), q=pkt.get("joints"), eef=pkt.get("eef"),
            finger=pkt.get("finger") if pkt.get("finger") is not None else 0.04,
            cam="front", step=step,
        )
    if pkt.get("wrist_depth") is None or pkt.get("wrist_extrinsic") is None:
        return None
    return pg.Frame(
        rgb=pkt.get("wrist"), depth=pkt.get("wrist_depth"), extrinsic=pkt.get("wrist_extrinsic"),
        K=pkt.get("wrist_intrinsics"), q=pkt.get("joints"), eef=pkt.get("eef"),
        finger=pkt.get("finger") if pkt.get("finger") is not None else 0.04,
        cam="wrist", step=step,
    )


def analyze_video(video_frames: list[dict], reset_pkt: dict, instruction: str, log=print) -> dict:
    """Compile-time video analysis: find cubes, bind to containers at cover, track through video."""
    all_frames = list(video_frames) + [reset_pkt]
    n_total = len(all_frames)
    reqs, instr_uncertain = parse_instruction(instruction)
    needed_colours = [r["colour"] for r in reqs]

    # Step 1: Scan early frames (0..min(n_total, 120)) to locate uncovered cubes and cover transition
    cube_candidates = []
    t_cover = None
    tall_obs_raw = []
    scan_indices = list(range(0, min(n_total, 120), 2))
    if min(n_total - 1, 119) not in scan_indices:
        scan_indices.append(min(n_total - 1, 119))

    for idx in scan_indices:
        pkt = all_frames[idx]
        fr_f = _to_frame(pkt, "front", idx)
        fr_w = _to_frame(pkt, "wrist", idx)
        sc = detect_merged(fr_f, fr_w, merge_dist=0.045)
        for d in sc.dropped:
            if d.kind == "tall" or d.top > 0.12:
                tall_obs_raw.append(d)
        if not sc.objects:
            continue
        tops = [o.top for o in sc.objects]
        med_top = float(np.median(tops))
        # Uncovered cubes: top around 0.033 m (< 0.052 m)
        low_objs = [o for o in sc.objects if o.top < 0.052]
        high_objs = [o for o in sc.objects if o.top >= 0.052]
        if low_objs and len(low_objs) >= len(high_objs) and med_top < 0.052:
            cube_candidates.append((idx, sc))
        elif len(high_objs) >= max(3, len(cube_candidates[-1][1].objects) if cube_candidates else 3) and med_top >= 0.055:
            if cube_candidates:
                t_cover = idx
                break

    # Refine t_cube_last and t_cover at 1-frame resolution around the transition
    t_cube_last = cube_candidates[-1][0] if cube_candidates else None
    if t_cube_last is not None and t_cover is not None:
        for idx in range(t_cube_last + 1, t_cover + 1):
            pkt = all_frames[idx]
            sc = detect_merged(_to_frame(pkt, "front", idx), _to_frame(pkt, "wrist", idx), merge_dist=0.045)
            if not sc.objects:
                continue
            if float(np.median([o.top for o in sc.objects])) < 0.052:
                t_cube_last = idx
            else:
                t_cover = idx
                break

    # Extract cubes with both raw & white-balanced colour on t_cube_last (and t_cube_last - 1 fallback)
    cubes = []
    if t_cube_last is not None:
        pkt = all_frames[t_cube_last]
        fr_f = _to_frame(pkt, "front", t_cube_last)
        fr_w = _to_frame(pkt, "wrist", t_cube_last)
        sc_raw = detect_merged(fr_f, fr_w, merge_dist=0.045, white_balance=False)
        sc_wb = detect_merged(fr_f, fr_w, merge_dist=0.045, white_balance=True)
        for o in sc_raw.objects:
            if o.top >= 0.055:
                continue
            wb_match = min(sc_wb.objects, key=lambda w: np.linalg.norm(np.asarray(w.xy) - np.asarray(o.xy)), default=None)
            wb_rgb = wb_match.colour["rgb"] if (wb_match and np.linalg.norm(np.asarray(wb_match.xy) - np.asarray(o.xy)) < 0.03) else o.colour["rgb"]
            wb_col = wb_match.colour["name"] if (wb_match and np.linalg.norm(np.asarray(wb_match.xy) - np.asarray(o.xy)) < 0.03) else o.colour["name"]
            cubes.append({
                "id": len(cubes) + 1,
                "xy": np.asarray(o.xy, dtype=float),
                "area": float(o.area),
                "top": float(o.top),
                "rgb": o.colour["rgb"],
                "colour": o.colour["name"],
                "hue_colour": hue_colour_name(o.colour["rgb"]),
                "wb_colour": wb_col,
                "wb_hue_colour": hue_colour_name(wb_rgb),
                "h": o.colour.get("h", 0.0),
                "s": o.colour.get("s", 0.0),
                "v": o.colour.get("v", 0.0),
            })

    # If no cover transition found yet, search further
    if t_cover is None:
        start_s = (t_cube_last + 1) if t_cube_last is not None else 0
        for idx in range(start_s, n_total):
            pkt = all_frames[idx]
            sc = detect_merged(_to_frame(pkt, "front", idx), _to_frame(pkt, "wrist", idx), merge_dist=0.045)
            if sc.objects and float(np.median([o.top for o in sc.objects])) >= 0.055:
                t_cover = idx
                break

    # Calibrate FastContainerDetector on t_cover (or reset_pkt)
    fast = FastContainerDetector(h_min=0.035)
    cal_idx = t_cover if t_cover is not None else n_total - 1
    fast.calibrate_plane(_to_frame(all_frames[cal_idx], "front", cal_idx))
    if all_frames[cal_idx].get("wrist_depth") is not None:
        fast.calibrate_plane(_to_frame(all_frames[cal_idx], "wrist", cal_idx))

    # Measure median container area from t_cover & final video frame
    cover_containers = []
    if t_cover is not None:
        sc_cov = detect_merged(_to_frame(all_frames[t_cover], "front", t_cover),
                               _to_frame(all_frames[t_cover], "wrist", t_cover), merge_dist=0.045)
        for d in sc_cov.dropped:
            if d.kind == "tall" or d.top > 0.12:
                tall_obs_raw.append(d)
        cov_objs = [o for o in sc_cov.objects if o.top >= 0.050]
        if len(cov_objs) >= 3:
            fast.expected_area = float(np.median([o.area for o in cov_objs]))
        cover_containers = [{"xy": np.asarray(o.xy, dtype=float), "area": float(o.area), "top": float(o.top)} for o in cov_objs]

    # Bind cubes to cover_containers via 1-to-1 Hungarian assignment
    cube_bindings = {}
    unbound_cubes = []
    if cubes and cover_containers:
        C = np.linalg.norm(
            np.array([c["xy"] for c in cubes])[:, None, :] - np.array([b["xy"] for b in cover_containers])[None, :, :],
            axis=2,
        )
        ri, ci = linear_sum_assignment(C)
        used_cubes = set()
        for a, b in zip(ri, ci):
            if C[a, b] < 0.08:
                cube_bindings[b + 1] = cubes[a]
                used_cubes.add(a)
        unbound_cubes = [cubes[i] for i in range(len(cubes)) if i not in used_cubes]

    # Cluster static tall obstacles
    tall_obstacles = _cluster_tall(tall_obs_raw)
    # Also check reset frame for tall obstacles & container count
    sc_reset = detect_merged(_to_frame(reset_pkt, "front", n_total - 1),
                             _to_frame(reset_pkt, "wrist", n_total - 1),
                             merge_dist=0.045, expected_area=fast.expected_area)
    for d in sc_reset.dropped:
        if d.kind == "tall" or d.top > 0.12:
            tall_obs_raw.append(d)
    tall_obstacles = _cluster_tall(tall_obs_raw)

    # Track containers through all remaining frames from t_cover+1 .. n_total-1
    tracker = ContainerTracker()
    if cover_containers:
        src0 = all_frames[t_cover].get("src_index", t_cover)
        tracker.init_from_containers(cover_containers, cube_bindings, step=src0)
        for idx in range(t_cover + 1, n_total):
            pkt = all_frames[idx]
            dets = fast.detect(_to_frame(pkt, "front", idx), _to_frame(pkt, "wrist", idx), merge_dist=0.045)
            src_idx = pkt.get("src_index", idx)
            tracker.step(dets, src_idx=src_idx)

    # Evidence self-checks
    reasons = []
    if instr_uncertain:
        reasons.append("instruction wording uncertain")
    if not cubes:
        reasons.append("no uncovered cubes found in video")
    if t_cover is None or not cover_containers:
        reasons.append("cover transition not found")
    if unbound_cubes:
        reasons.append(f"{len(unbound_cubes)} cube(s) not bound to a container")
    if cover_containers and len(cubes) > len(cover_containers):
        reasons.append(f"more cubes ({len(cubes)}) than containers ({len(cover_containers)})")
    # Check every needed colour exists in bound cubes
    bound_cubes = [b for b in cube_bindings.values() if b is not None]
    target_track_ids = []
    for req in reqs:
        col = req["colour"]
        matches = [(tid, tr["cube"]) for tid, tr in tracker.tracks.items()
                   if tr["cube"] is not None and colour_matches(col, tr["cube"])[0]]
        if not matches:
            reasons.append(f"needed colour {col!r} not found in tracked containers")
        else:
            for tid, _ in matches:
                if tid not in target_track_ids:
                    target_track_ids.append(tid)
    # Check tracker health for target tracks
    h = tracker.health(target_ids=target_track_ids or None)
    ok_th, th_reasons = ec.tracker_health(h, max_merges=0, max_unseen=15,
                                          keys=target_track_ids if target_track_ids else None)
    if not ok_th:
        reasons.extend(th_reasons)
    # Check count stability at reset
    reset_objs = [o for o in sc_reset.objects if o.top >= 0.050]
    if cover_containers and abs(len(reset_objs) - len(cover_containers)) > 1:
        reasons.append(f"container count changed {len(cover_containers)} -> {len(reset_objs)}")

    if log:
        log(f"vus compile analysis: t_cube_last={t_cube_last} t_cover={t_cover} cubes={len(cubes)} "
            f"containers={len(cover_containers)} tall={len(tall_obstacles)} merges={h['merges']} "
            f"reasons={reasons}")

    return {
        "requests": reqs,
        "t_cube_last": t_cube_last,
        "t_cover": t_cover,
        "cubes": cubes,
        "cover_containers": cover_containers,
        "tall_obstacles": tall_obstacles,
        "tracker": tracker,
        "fast_detector": fast,
        "reset_scene": sc_reset,
        "target_track_ids": target_track_ids,
        "uncertain": bool(reasons),
        "reasons": reasons,
    }


def _cluster_tall(dropped_list: list, dist: float = 0.06) -> list[dict]:
    if not dropped_list:
        return []
    clusters = []
    for d in dropped_list:
        xy = np.asarray(d.xy, dtype=float)
        placed = False
        for c in clusters:
            if np.linalg.norm(c["xy"] - xy) < dist:
                c["pts"].append(xy)
                c["tops"].append(float(d.top))
                c["ls"].append(float(d.length))
                c["ws"].append(float(d.width))
                c["xy"] = np.mean(c["pts"], axis=0)
                placed = True
                break
        if not placed:
            clusters.append({"xy": xy, "pts": [xy], "tops": [float(d.top)],
                             "ls": [float(d.length)], "ws": [float(d.width)]})
    # Keep obstacles seen repeatedly (or at least 2 observations)
    out = []
    for c in clusters:
        if len(c["pts"]) >= 2:
            out.append({
                "xy": c["xy"],
                "top": float(np.median(c["tops"])),
                "length": float(np.median(c["ls"])),
                "width": float(np.median(c["ws"])),
            })
    return out
