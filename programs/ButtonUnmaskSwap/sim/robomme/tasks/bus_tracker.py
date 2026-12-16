"""Geometry-first multi-view perception & 20 Hz occlusion-aware tracker for ButtonUnmaskSwap.

Uses strictly public RGB-D observations, camera intrinsics/extrinsics, and robot proprioception.
"""
from __future__ import annotations

import colorsys
import math
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from tasks import plus_geo as pg

COLOR_WORDS = (
    "red", "green", "blue", "yellow", "orange", "purple", "violet",
    "magenta", "pink", "cyan", "teal", "black", "white", "grey", "gray", "brown",
)

COLOR_CANON = {
    "gray": "grey",
    "violet": "purple",
    "teal": "cyan",
    "turquoise": "cyan",
}


def canon_color(c: str) -> str:
    c = str(c or "").strip().lower()
    return COLOR_CANON.get(c, c)


def classify_cube_color(rgb) -> tuple[str, dict]:
    """Fine-grained HSV/RGB color classifier distinguishing orange vs yellow, purple vs magenta, etc."""
    r, g, b = [float(x) / 255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    deg = h * 360.0
    stats = {
        "rgb": [int(round(r * 255)), int(round(g * 255)), int(round(b * 255))],
        "h": round(deg, 1),
        "s": round(s, 3),
        "v": round(v, 3),
    }
    if v < 0.28 and s < 0.35:
        return "black", stats
    if s < 0.22:
        if v > 0.72:
            return "white", stats
        if v > 0.30:
            return "grey", stats
        return "black", stats
    if deg < 18.0 or deg >= 342.0:
        name = "red"
    elif deg < 49.0:
        name = "orange" if v > 0.45 else "brown"
    elif deg < 76.0:
        name = "yellow"
    elif deg < 165.0:
        name = "green"
    elif deg < 200.0:
        name = "cyan"
    elif deg < 258.0:
        name = "blue"
    elif deg < 305.0:
        name = "purple"
    elif deg < 342.0:
        name = "pink" if v > 0.75 and s < 0.75 else "magenta"
    else:
        name = "red"
    return name, stats


def parse_instruction_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the task instruction."""
    txt = str(instruction or "").lower()
    m_then = re.search(r"\b(then|pick\s+up)\b", txt)
    tail = txt[m_then.start():] if m_then else txt
    pat = r"\b(" + "|".join(COLOR_WORDS) + r")\s+(?:cube|block|object|box|item|target)\b"
    found = [canon_color(m.group(1)) for m in re.finditer(pat, tail)]
    if found:
        return found
    pat2 = r"\b(" + "|".join(COLOR_WORDS) + r")\b"
    return [canon_color(m.group(1)) for m in re.finditer(pat2, tail)]


def refine_button_cap_xy(depth_mm, ext, K, approx_xy, table_z=0.0, radius=0.055):
    """Find exact circular cap center of a button from its highest depth pixels (top 6 mm)."""
    d_arr = np.asarray(depth_mm, dtype=float).squeeze()
    world = pg.backproject(d_arr, ext, K)
    valid = (d_arr > 50.0) & (d_arr < 4000.0) & np.isfinite(world[..., 2])
    dx = world[..., 0] - approx_xy[0]
    dy = world[..., 1] - approx_xy[1]
    z = world[..., 2] - table_z
    near = valid & ((dx * dx + dy * dy) <= radius * radius) & (z > 0.012) & (z < 0.065)
    if int(near.sum()) < 8:
        return np.asarray(approx_xy, dtype=float), 0.033
    zs = z[near]
    top = float(np.percentile(zs, 95))
    cap = near & (z >= top - 0.006)
    if int(cap.sum()) < 5:
        cap = near & (z >= top - 0.010)
    cx = float(np.median(world[..., 0][cap]))
    cy = float(np.median(world[..., 1][cap]))
    return np.array([cx, cy], dtype=float), top


@dataclass
class CubeBind:
    cube_id: int
    xy: np.ndarray
    color: str
    rgb: list
    area_cm2: float
    top: float
    bbox_wrist: Optional[list] = None
    bbox_front: Optional[list] = None


@dataclass
class ContainerTrack:
    tid: int
    xy: np.ndarray
    v: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    color: Optional[str] = None
    cube_rgb: Optional[list] = None
    cube_id: Optional[int] = None
    miss: int = 0
    seen_count: int = 1
    last_seen_step: int = 0
    occluded_by: Optional[str] = None
    picked: bool = False
    ever_picked: bool = False
    history: list = field(default_factory=list)   # [(step, [x, y])]

    def record(self, step: int):
        self.history.append((int(step), [float(self.xy[0]), float(self.xy[1])]))
        if len(self.history) > 120:
            self.history = self.history[-120:]


def _split_large_blob(mask: np.ndarray, expected_cells: float, x0: float, y0: float, cell: float):
    """Split a merged 2- or 3-container blob using distance-transform peaks + k-means."""
    cnt = int(mask.sum())
    k = max(2, int(round(cnt / max(expected_cells, 1.0))))
    k = min(k, 4)
    xs, ys = np.where(mask)
    pts = np.column_stack([xs.astype(float), ys.astype(float)])
    dist = ndimage.distance_transform_edt(mask)
    seeds = []
    d_copy = dist.copy()
    min_sep_cells = max(6.0, math.sqrt(expected_cells) * 0.65)
    for _ in range(k):
        idx = int(np.argmax(d_copy))
        if d_copy.flat[idx] <= 0:
            break
        rx, ry = np.unravel_index(idx, d_copy.shape)
        seeds.append(np.array([float(rx), float(ry)]))
        gx, gy = np.ogrid[:d_copy.shape[0], :d_copy.shape[1]]
        d_copy[(gx - rx) ** 2 + (gy - ry) ** 2 <= min_sep_cells ** 2] = 0.0
    if len(seeds) < 2:
        mu = pts.mean(0)
        cov = np.cov((pts - mu).T) if len(pts) > 2 else np.eye(2)
        _, vecs = np.linalg.eigh(cov)
        axis = vecs[:, -1]
        proj = (pts - mu) @ axis
        qs = np.linspace(0.25, 0.75, k)
        seeds = [mu + np.quantile(proj, q) * axis for q in qs]
    centers = np.array(seeds, dtype=float)
    for _ in range(8):
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(d2, axis=1)
        new_c = []
        for j in range(len(centers)):
            sel = pts[assign == j]
            new_c.append(sel.mean(0) if len(sel) > 0 else centers[j])
        centers = np.array(new_c, dtype=float)
    out = []
    d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    assign = np.argmin(d2, axis=1)
    for j in range(len(centers)):
        sel = pts[assign == j]
        if len(sel) < max(20, int(0.25 * expected_cells)):
            continue
        cx = x0 + (sel[:, 0].mean() + 0.5) * cell
        cy = y0 + (sel[:, 1].mean() + 0.5) * cell
        area_cm2 = len(sel) * (cell * 100.0) ** 2
        out.append((cx, cy, area_cm2))
    return out


def detect_containers_fast(
    depth_mm: np.ndarray,
    ext: np.ndarray,
    K: Optional[np.ndarray],
    q: np.ndarray,
    eef: np.ndarray,
    finger: float,
    table_z: float = 0.0,
    expected_area_cm2: float = 36.0,
    button_xys: tuple = (),
    z_lo: float = 0.044,
    z_hi: float = 0.112,
    held_xy: Optional[np.ndarray] = None,
):
    """Fast (~15 ms) vectorized detector for containers and tall occluder in one view."""
    if depth_mm is None or ext is None:
        return [], None
    d_arr = np.asarray(depth_mm, dtype=float).squeeze()
    world = pg.backproject(d_arr, ext, K)
    valid = (d_arr > 50.0) & (d_arr < 4500.0) & np.isfinite(world[..., 2])
    rmask = pg.robot_mask(world, q, eef=eef, finger=finger, margin=0.018)
    ok = valid & (~rmask)
    x = world[..., 0]
    y = world[..., 1]
    z = world[..., 2] - table_z

    if held_xy is not None:
        h_mask = ((x - held_xy[0]) ** 2 + (y - held_xy[1]) ** 2) < 0.068 ** 2
        ok = ok & (~h_mask)

    in_ws = ok & (x >= -0.45) & (x <= 0.30) & (y >= -0.40) & (y <= 0.40)

    tall_px = in_ws & (z > 0.145) & (x > 0.11)
    tall_box = None
    if int(tall_px.sum()) > 20:
        txs = x[tall_px]
        tys = y[tall_px]
        tzs = z[tall_px]
        tall_box = {
            "x": float(np.median(txs)),
            "y_min": float(np.percentile(tys, 3)),
            "y_max": float(np.percentile(tys, 97)),
            "y_med": float(np.median(tys)),
            "z_max": float(np.percentile(tzs, 97)),
        }

    cell = 0.004
    x0, y0 = -0.44, -0.38
    nx, ny = int(round(0.66 / cell)), int(round(0.76 / cell))
    c_px = in_ws & (z >= z_lo) & (z <= z_hi) & (x <= 0.185)
    if tall_box is not None:
        c_px = c_px & ~(
            (np.abs(x - tall_box["x"]) < 0.035)
            & (y >= tall_box["y_min"] - 0.015)
            & (y <= tall_box["y_max"] + 0.015)
        )
    if not np.any(c_px):
        return [], tall_box

    ix = np.clip(((x[c_px] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((y[c_px] - y0) / cell).astype(int), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=bool)
    zgrid = np.zeros((nx, ny), dtype=float)
    grid[ix, iy] = True
    np.maximum.at(zgrid, (ix, iy), z[c_px])
    grid = ndimage.binary_closing(grid, structure=ndimage.generate_binary_structure(2, 1))
    lab, n = ndimage.label(grid)

    exp_cells = expected_area_cm2 / ((cell * 100.0) ** 2)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        cnt = int(m.sum())
        area_cm2 = cnt * (cell * 100.0) ** 2
        if area_cm2 < 7.5:
            continue
        top_val = float(np.percentile(zgrid[m & (zgrid > 0)], 90)) if np.any(m & (zgrid > 0)) else 0.070
        if area_cm2 > expected_area_cm2 * 1.75:
            parts = _split_large_blob(m, exp_cells, x0, y0, cell)
            # Only accept split if parts are physically separated (>= 5.2 cm; a container is ~7 cm wide!)
            if len(parts) >= 2 and all(
                (parts[a][0] - parts[b][0]) ** 2 + (parts[a][1] - parts[b][1]) ** 2 >= 0.052 ** 2
                for a in range(len(parts)) for b in range(a + 1, len(parts))
            ):
                for cx, cy, pa in parts:
                    if any((cx - bx) ** 2 + (cy - by) ** 2 < 0.035 ** 2 for bx, by in button_xys):
                        continue
                    out.append({"xy": np.array([cx, cy], dtype=float), "area_cm2": pa, "top": top_val, "split": True})
                continue
        # Use top-face cells (z >= top_val - 0.012) to eliminate oblique front-wall +x perspective bias!
        top_m = m & (zgrid >= top_val - 0.012)
        if int(top_m.sum()) >= 12:
            xs, ys = np.where(top_m)
        else:
            xs, ys = np.where(m)
        cx = x0 + (xs.mean() + 0.5) * cell
        cy = y0 + (ys.mean() + 0.5) * cell
        if any((cx - bx) ** 2 + (cy - by) ** 2 < 0.035 ** 2 for bx, by in button_xys):
            continue
        out.append({"xy": np.array([cx, cy], dtype=float), "area_cm2": area_cm2, "top": top_val, "split": False})
    return out, tall_box


def in_front_occluder_shadow(xy: np.ndarray, tall_box: Optional[dict], cam_eye=(0.30, 0.0, 0.40), obj_z=0.065) -> bool:
    """Return True if a container at `xy` (height obj_z) lies in the front-camera shadow of `tall_box`."""
    if tall_box is None:
        return False
    ox, oy = float(xy[0]), float(xy[1])
    cx, cy, cz = cam_eye
    tx = tall_box["x"]
    if ox >= tx - 0.005:
        return False
    denom = ox - cx
    if abs(denom) < 1e-6:
        return False
    alpha = (tx - cx) / denom
    if alpha <= 0.0 or alpha >= 1.0:
        return False
    ry = cy + alpha * (oy - cy)
    rz = cz + alpha * (obj_z - cz)
    margin = 0.032
    return (tall_box["y_min"] - margin <= ry <= tall_box["y_max"] + margin) and (0.0 <= rz <= tall_box["z_max"] + 0.02)


class ButtonUnmaskTracker:
    """Full lifecycle perception & 20 Hz multi-view occlusion-aware tracker for ButtonUnmaskSwap."""

    def __init__(self, instruction: str, front_K=None, wrist_K=None, log=None):
        self.instruction = instruction
        self.target_colors = parse_instruction_colors(instruction)
        self.front_K = front_K
        self.wrist_K = wrist_K
        self.log = log or (lambda *a, **k: None)

        self.table_z = 0.0
        self.buttons: list[np.ndarray] = []
        self.button_tops: list[float] = []
        self.cubes: list[CubeBind] = []
        self.tracks: dict[int, ContainerTrack] = {}
        self.covered = False
        self.cover_step: Optional[int] = None
        self.expected_area_cm2 = 36.0
        self.container_top = 0.072
        self.lighting_shifted = False
        self.tall_box: Optional[dict] = None
        self.ever_had_tall = False

        self.merges: list[dict] = []
        self.pillar_crossings: dict[int, dict] = {}   # tid -> {"step": int, "other": int, "frames": [(t, rgb)], "entry_uv_xy": [x,y]}
        self.max_scene_speed = 0.0
        self.speed_hist: list[tuple[int, float]] = []
        self.still_streak = 0
        self.ever_moved = False
        self.last_step = -1
        self.n_expected_containers: Optional[int] = None

        self.rgb_ring: list[tuple[int, np.ndarray]] = []
        self.rgb_ring_max = 60

    def _keep_rgb(self, step: int, front_rgb: Optional[np.ndarray]):
        if front_rgb is None:
            return
        self.rgb_ring.append((int(step), front_rgb.copy()))
        if len(self.rgb_ring) > self.rgb_ring_max:
            self.rgb_ring = self.rgb_ring[-self.rgb_ring_max:]

    def init_from_frame0(self, front_fr: pg.Frame, wrist_fr: Optional[pg.Frame]):
        """Run full plus_geo detection on t=0 (front + wrist) to find table_z, buttons, and exposed cubes."""
        sf = pg.detect(front_fr)
        if sf.plane is not None:
            self.table_z = float(sf.plane[2])
        sw = pg.detect(wrist_fr) if wrist_fr is not None else None
        # Detect global lighting / tint shift using robot white link reference
        for fr_c, sc_c, cam_n in ((front_fr, sf, "front"), (wrist_fr, sw, "wrist")):
            if fr_c is not None and sc_c is not None and sc_c.robot is not None:
                gain = pg.robot_white_gain(fr_c.rgb, sc_c.robot, ref=pg.WHITE_REF.get(cam_n, 180.0))
                if gain is not None and (float(np.max(np.abs(gain - 1.0))) > 0.18 or float(np.max(gain) / max(np.min(gain), 1e-3)) > 1.18):
                    self.lighting_shifted = True
        for o in sf.dropped:
            if o.kind == "tall" and o.xy[0] > 0.11:
                self.ever_had_tall = True

        views = [front_fr] + ([wrist_fr] if wrist_fr is not None else [])
        sb = pg.detect_views(views, merge_dist=0.028, prefer="wrist")

        btns, cubes, conts = [], [], []
        for ob in sb.objects:
            area_cm2 = float(ob.area) * 1e4
            # Buttons are geometrically distinct from cubes (area >= 33 cm2 vs cubes 10-15 cm2); never gate by color/saturation
            # because tinted lighting raises white button saturation above 0.30!
            if ob.top <= 0.052 and area_cm2 >= 33.0:
                btns.append(ob)
            elif ob.top <= 0.052 and 2.5 <= area_cm2 <= 32.0:
                cubes.append(ob)
            elif ob.top > 0.052 and area_cm2 >= 18.0:
                conts.append(ob)
        # Fallback for smaller-scale buttons (area 22-32 cm2, near robot side x < -0.05)
        if len(btns) < 2:
            rem_cubes = []
            for ob in cubes:
                area_cm2 = float(ob.area) * 1e4
                is_achrom = self.lighting_shifted or bool(ob.colour.get("achromatic", False)) or float(ob.colour.get("s", 1.0)) < 0.28
                if len(btns) < 2 and area_cm2 >= 22.0 and is_achrom and float(ob.xy[0]) < -0.05:
                    btns.append(ob)
                else:
                    rem_cubes.append(ob)
            cubes = rem_cubes

        self.buttons = []
        self.button_tops = []
        btns.sort(key=lambda o: -float(o.xy[1]))
        for b in btns:
            if wrist_fr is not None and wrist_fr.depth is not None:
                cxy, top = refine_button_cap_xy(wrist_fr.depth, wrist_fr.extrinsic, wrist_fr.K, b.xy, self.table_z)
            elif front_fr.depth is not None:
                cxy, top = refine_button_cap_xy(front_fr.depth, front_fr.extrinsic, front_fr.K, b.xy, self.table_z)
            else:
                cxy, top = np.asarray(b.xy, dtype=float), float(b.top)
            self.buttons.append(cxy)
            self.button_tops.append(top)

        if cubes:
            self._ingest_cubes(cubes, sw, sf)

        self.log(
            f"tracker init@t0: table_z={self.table_z:.4f} buttons={len(self.buttons)} "
            f"cubes={len(self.cubes)} conts_t0={len(conts)} tall={self.ever_had_tall} "
            f"targets={self.target_colors}"
        )
        return sf, sw, sb

    def _ingest_cubes(self, cube_objs, sw: Optional[pg.Scene], sf: Optional[pg.Scene]):
        """Bind or update exposed cubes from detected small low objects."""
        for ob in cube_objs:
            xy = np.asarray(ob.xy, dtype=float)
            match = None
            for c in self.cubes:
                if np.linalg.norm(c.xy - xy) < 0.038:
                    match = c
                    break
            cname, cstats = classify_cube_color(ob.colour["rgb"])
            bw = None
            if sw is not None:
                best = min(sw.objects, key=lambda o: float(np.linalg.norm(o.xy - xy)), default=None)
                if best is not None and float(np.linalg.norm(best.xy - xy)) < 0.035:
                    bw = list(best.bbox)
                    cname, cstats = classify_cube_color(best.colour["rgb"])
            bf = None
            if sf is not None:
                best = min(sf.objects, key=lambda o: float(np.linalg.norm(o.xy - xy)), default=None)
                if best is not None and float(np.linalg.norm(best.xy - xy)) < 0.035:
                    bf = list(best.bbox)
            if match is None:
                cid = len(self.cubes) + 1
                self.cubes.append(
                    CubeBind(
                        cube_id=cid,
                        xy=xy,
                        color=cname,
                        rgb=cstats["rgb"],
                        area_cm2=float(ob.area) * 1e4,
                        top=float(ob.top),
                        bbox_wrist=bw,
                        bbox_front=bf,
                    )
                )
            else:
                match.xy = 0.7 * match.xy + 0.3 * xy
                if bw is not None and match.bbox_wrist is None:
                    match.bbox_wrist = bw
                if bf is not None and match.bbox_front is None:
                    match.bbox_front = bf

    def apply_vlm_cube_binding(self, color_to_cube_id: dict[str, int]):
        """Override/refine cube color bindings from a high-effort VLM compile call."""
        by_id = {c.cube_id: c for c in self.cubes}
        for col, cid in color_to_cube_id.items():
            col_c = canon_color(col)
            if cid in by_id:
                for other in self.cubes:
                    if other.cube_id != cid and canon_color(other.color) == col_c:
                        other.color = f"other_{other.color}"
                by_id[cid].color = col_c
                for tr in self.tracks.values():
                    if tr.cube_id == cid:
                        tr.color = col_c
                    elif tr.color == col_c and tr.cube_id != cid:
                        tr.color = f"other_{col_c}"

    def _detect_exposed_cubes_fast(self, depth_mm, ext, K, rgb, q, eef, finger):
        """Detect newly exposed cubes during original RoboMME unmasking (bins lifted at t=10..55)."""
        fr = pg.Frame(
            rgb=rgb, depth=depth_mm, extrinsic=ext, K=K, q=q, eef=eef, finger=finger, cam="front", step=self.last_step
        )
        sc = pg.detect(fr)
        new_cubes = []
        for ob in sc.objects:
            a = float(ob.area) * 1e4
            if ob.top <= 0.048 and 4.0 <= a <= 30.0:
                if any(np.linalg.norm(ob.xy - b) < 0.045 for b in self.buttons):
                    continue
                new_cubes.append(ob)
        if new_cubes:
            self._ingest_cubes(new_cubes, None, sc)

    def _fuse_views(self, dets_f: list[dict], dets_w: list[dict], tall_box: Optional[dict]) -> list[dict]:
        """Fuse front and wrist container detections with physical min-separation NMS (>= 5.2 cm).

        Near the tall occluder edge, a partially occluded front detection centroid can shift 2-3.5 cm
        relative to the unoccluded wrist view; merging within 4.8 cm and enforcing physical NMS prevents
        phantom duplicate detections on the same container.
        """
        fused = []
        used_w = set()
        for df in dets_f:
            best_j, best_d = -1, 0.048
            for j, dw in enumerate(dets_w):
                if j in used_w:
                    continue
                d = float(np.linalg.norm(df["xy"] - dw["xy"]))
                if d < best_d:
                    best_d, best_j = d, j
            if best_j >= 0:
                used_w.add(best_j)
                dw = dets_w[best_j]
                if in_front_occluder_shadow(dw["xy"], tall_box) or df["area_cm2"] < 0.72 * dw["area_cm2"]:
                    xy = dw["xy"].copy()
                else:
                    xy = 0.60 * dw["xy"] + 0.40 * df["xy"]
                fused.append({
                    "xy": xy,
                    "area_cm2": max(df["area_cm2"], dw["area_cm2"]),
                    "src": "both",
                    "split": df["split"] or dw["split"],
                })
            else:
                fused.append({"xy": df["xy"].copy(), "area_cm2": df["area_cm2"], "src": "front", "split": df["split"]})
        for j, dw in enumerate(dets_w):
            if j not in used_w:
                fused.append({"xy": dw["xy"].copy(), "area_cm2": dw["area_cm2"], "src": "wrist", "split": dw["split"]})

        # Physical NMS: two real ~7 cm containers cannot be < 5.0 cm apart! Keep larger / multi-view detection.
        fused.sort(key=lambda d: (d["src"] == "both", d["area_cm2"]), reverse=True)
        kept = []
        for d in fused:
            if any(float(np.linalg.norm(d["xy"] - k["xy"])) < 0.050 for k in kept):
                continue
            kept.append(d)
        return kept

    def update(
        self,
        step: int,
        front_rgb: np.ndarray,
        front_depth: np.ndarray,
        front_ext: np.ndarray,
        q: np.ndarray,
        eef: np.ndarray,
        finger: float,
        wrist_rgb: Optional[np.ndarray] = None,
        wrist_depth: Optional[np.ndarray] = None,
        wrist_ext: Optional[np.ndarray] = None,
        held_tid: Optional[int] = None,
    ):
        """Advance tracker by one 20 Hz control step."""
        dt = max(1, step - self.last_step) * 0.05 if self.last_step >= 0 else 0.05
        self.last_step = step
        self._keep_rgb(step, front_rgb)

        btn_xys = tuple((float(b[0]), float(b[1])) for b in self.buttons)
        held_xy = np.asarray(eef[:2], dtype=float) if held_tid is not None else None

        dets_f, tall_box = detect_containers_fast(
            front_depth, front_ext, self.front_K, q, eef, finger,
            table_z=self.table_z, expected_area_cm2=self.expected_area_cm2,
            button_xys=btn_xys, held_xy=held_xy,
        )
        if tall_box is not None:
            self.tall_box = tall_box
            self.ever_had_tall = True

        dets_w = []
        if wrist_depth is not None and wrist_ext is not None and float(eef[2]) >= 0.125:
            dets_w, _ = detect_containers_fast(
                wrist_depth, wrist_ext, self.wrist_K, q, eef, finger,
                table_z=self.table_z, expected_area_cm2=self.expected_area_cm2,
                button_xys=btn_xys, held_xy=held_xy,
            )

        dets = self._fuse_views(dets_f, dets_w, self.tall_box)

        if not self.covered:
            if len(self.cubes) < max(3, len(self.target_colors)) and len(dets) <= 1 and step % 3 == 0:
                self._detect_exposed_cubes_fast(front_depth, front_ext, self.front_K, front_rgb, q, eef, finger)
            min_cover = max(2, len(self.cubes) - 2) if self.cubes else 3
            if len(self.cubes) >= max(1, len(self.target_colors)) and len(dets) >= min_cover:
                self._bind_initial_containers(step, dets)
            return

        clean_areas = [d["area_cm2"] for d in dets if not d["split"] and 20.0 <= d["area_cm2"] <= 55.0]
        if len(clean_areas) >= 3:
            self.expected_area_cm2 = 0.9 * self.expected_area_cm2 + 0.1 * float(np.median(clean_areas))
        clean_tops = [d.get("top", 0.072) for d in dets_f if not d["split"] and 0.048 <= d.get("top", 0.0) <= 0.110]
        if len(clean_tops) >= 3:
            self.container_top = 0.9 * self.container_top + 0.1 * float(np.median(clean_tops))

        active_tids = [tid for tid, tr in self.tracks.items() if tid != held_tid]
        if held_tid is not None and held_tid in self.tracks:
            htr = self.tracks[held_tid]
            htr.xy = np.asarray(eef[:2], dtype=float).copy()
            htr.v = np.zeros(2, dtype=float)
            htr.miss = 0
            htr.picked = True
            htr.ever_picked = True
            htr.record(step)

        if not active_tids:
            return

        preds = {}
        for tid in active_tids:
            tr = self.tracks[tid]
            tr.picked = False
            # Gentler decay while crossing pillar shadow so exit prediction stays accurate
            if tr.occluded_by == "pillar" and tr.miss <= 14:
                decay = 0.96 ** max(0, tr.miss - 1)
            else:
                decay = 0.90 ** max(0, tr.miss - 2)
            pxy = tr.xy + tr.v * dt * decay
            pxy[0] = float(np.clip(pxy[0], -0.40, 0.19))
            pxy[1] = float(np.clip(pxy[1], -0.34, 0.34))
            preds[tid] = pxy

        n_tr = len(active_tids)
        n_dt = len(dets)
        matched_tr = set()
        matched_dt = set()
        step_speeds = []

        if n_dt > 0:
            BIG = 1e6
            cost = np.full((n_tr, n_dt), BIG, dtype=float)
            for i, tid in enumerate(active_tids):
                tr = self.tracks[tid]
                pxy = preds[tid]
                gate = min(0.145, 0.058 + 0.009 * tr.miss)
                occ_pillar = in_front_occluder_shadow(pxy, self.tall_box)
                occ_robot = float(np.linalg.norm(pxy - eef[:2])) < 0.095 and float(eef[2]) < 0.17
                if occ_pillar or occ_robot:
                    gate = min(0.165, gate + 0.025)
                for j, d in enumerate(dets):
                    dist = float(np.linalg.norm(pxy - d["xy"]))
                    if dist <= gate:
                        d_raw = float(np.linalg.norm(tr.xy - d["xy"]))
                        cost[i, j] = 0.85 * dist + 0.15 * d_raw

            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] >= BIG * 0.5:
                    continue
                tid = active_tids[i]
                tr = self.tracks[tid]
                new_xy = dets[j]["xy"]
                disp = new_xy - tr.xy
                inst_v = disp / max(dt * (tr.miss + 1), 0.05)
                spd = float(np.linalg.norm(inst_v))
                if spd > 0.45:
                    inst_v = inst_v * (0.45 / spd)
                    spd = 0.45
                if tr.miss == 0:
                    tr.v = 0.55 * tr.v + 0.45 * inst_v
                    step_speeds.append(spd)
                else:
                    was_robot = (tr.occluded_by == "robot") or (
                        float(eef[2]) < 0.21 and float(np.linalg.norm(tr.xy - eef[:2])) < 0.105
                    )
                    tr.v = 0.35 * tr.v + 0.65 * inst_v
                    if not was_robot:
                        for other_tid in active_tids:
                            if other_tid == tid:
                                continue
                            otr = self.tracks[other_tid]
                            other_near_arm = float(eef[2]) < 0.21 and float(np.linalg.norm(otr.xy - eef[:2])) < 0.105
                            if otr.miss > 0 and otr.occluded_by != "robot" and not other_near_arm and float(np.linalg.norm(preds[other_tid] - new_xy)) < 0.075:
                                mrec = {
                                    "step": int(step),
                                    "tids": [int(tid), int(other_tid)],
                                    "colors": [tr.color, otr.color],
                                    "xy": np.round(new_xy, 3).tolist(),
                                    "dist": round(float(np.linalg.norm(preds[other_tid] - new_xy)), 4),
                                }
                                self.merges.append(mrec)
                                # Snapshot dense local RGB window covering entry -> exit for VLM disambiguation
                                win_frames = [(s, im.copy()) for s, im in self.rgb_ring[-24:]]
                                for mtid in (tid, other_tid):
                                    self.pillar_crossings[int(mtid)] = {
                                        "step": int(step),
                                        "other": int(other_tid if mtid == tid else tid),
                                        "frames": win_frames,
                                        "reason": f"reacq merge tids={[tid, other_tid]} d={mrec['dist']}m",
                                    }
                tr.xy = new_xy.copy()
                tr.miss = 0
                tr.seen_count += 1
                tr.last_seen_step = step
                tr.occluded_by = None
                tr.record(step)
                matched_tr.add(tid)
                matched_dt.add(j)

        # Second pass: ONLY re-acquire genuinely occluded tracks (miss >= 3) onto genuinely distinct detections
        # (never snap onto a detection within 5.2 cm of an already-matched track, and never teleport a visible miss==0 track!)
        matched_xys = [self.tracks[tid].xy for tid in matched_tr]
        rem_tids = [tid for tid in active_tids if tid not in matched_tr and self.tracks[tid].miss >= 3]
        rem_dts = [
            j for j in range(n_dt)
            if j not in matched_dt and all(float(np.linalg.norm(dets[j]["xy"] - mxy)) >= 0.052 for mxy in matched_xys)
        ]
        if rem_tids and rem_dts:
            BIG = 1e6
            c2 = np.full((len(rem_tids), len(rem_dts)), BIG, dtype=float)
            for i, tid in enumerate(rem_tids):
                gate2 = min(0.16, 0.058 + 0.006 * self.tracks[tid].miss)
                for j_idx, j in enumerate(rem_dts):
                    d = float(np.linalg.norm(preds[tid] - dets[j]["xy"]))
                    if d <= gate2:
                        c2[i, j_idx] = d
            r2, c_2 = linear_sum_assignment(c2)
            for i, j_idx in zip(r2, c_2):
                if c2[i, j_idx] >= BIG * 0.5:
                    continue
                tid = rem_tids[i]
                j = rem_dts[j_idx]
                tr = self.tracks[tid]
                tr.xy = dets[j]["xy"].copy()
                tr.v = np.zeros(2, dtype=float)
                tr.miss = 0
                tr.seen_count += 1
                tr.last_seen_step = step
                tr.occluded_by = None
                tr.record(step)
                matched_tr.add(tid)
                matched_dt.add(j)

        for tid in active_tids:
            if tid in matched_tr:
                continue
            tr = self.tracks[tid]
            tr.miss += 1
            tr.xy = preds[tid].copy()
            tr.v = tr.v * 0.88
            if in_front_occluder_shadow(tr.xy, self.tall_box):
                tr.occluded_by = "pillar"
            elif float(np.linalg.norm(tr.xy - eef[:2])) < 0.105 and float(eef[2]) < 0.17:
                tr.occluded_by = "robot"
                tr.v = tr.v * 0.4
            else:
                tr.occluded_by = "other"
            tr.record(step)

        # Genuine dual-occluded merges are already recorded above in self.merges and self.pillar_crossings
        # (avoid over-triggering on ordinary unmerged passes behind the tall pillar).

        if step_speeds:
            v_scene = float(np.percentile(step_speeds, 85)) if len(step_speeds) >= 3 else max(step_speeds)
            self.max_scene_speed = max(self.max_scene_speed, v_scene)
            self.speed_hist.append((step, v_scene))
            if len(self.speed_hist) > 60:
                self.speed_hist = self.speed_hist[-60:]
            if v_scene > 0.045:
                self.ever_moved = True
                self.still_streak = 0
            elif v_scene < 0.018:
                self.still_streak += 1
            else:
                self.still_streak = max(0, self.still_streak - 1)

    def _bind_initial_containers(self, step: int, dets: list[dict]):
        """Bind every detected container at covering time to the cube directly underneath it."""
        self.covered = True
        self.cover_step = step
        self.tracks = {}
        areas = [d["area_cm2"] for d in dets if 20.0 <= d["area_cm2"] <= 55.0]
        if areas:
            self.expected_area_cm2 = float(np.median(areas))

        used_cubes = set()
        used_dets = set()
        if self.cubes and dets:
            BIG = 1e6
            cost = np.full((len(self.cubes), len(dets)), BIG, dtype=float)
            for i, c in enumerate(self.cubes):
                for j, d in enumerate(dets):
                    dist = float(np.linalg.norm(c.xy - d["xy"]))
                    if dist <= 0.075:
                        cost[i, j] = dist
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] >= BIG * 0.5:
                    continue
                c = self.cubes[i]
                d = dets[j]
                tid = len(self.tracks) + 1
                tr = ContainerTrack(
                    tid=tid, xy=d["xy"].copy(), color=c.color, cube_rgb=list(c.rgb),
                    cube_id=c.cube_id, last_seen_step=step,
                )
                tr.record(step)
                self.tracks[tid] = tr
                used_cubes.add(i)
                used_dets.add(j)

        for i, c in enumerate(self.cubes):
            if i in used_cubes:
                continue
            tid = len(self.tracks) + 1
            tr = ContainerTrack(
                tid=tid, xy=c.xy.copy(), color=c.color, cube_rgb=list(c.rgb),
                cube_id=c.cube_id, miss=1, last_seen_step=step - 1, occluded_by="pillar",
            )
            tr.record(step)
            self.tracks[tid] = tr

        for j, d in enumerate(dets):
            if j in used_dets:
                continue
            tid = len(self.tracks) + 1
            tr = ContainerTrack(tid=tid, xy=d["xy"].copy(), color=None, last_seen_step=step)
            tr.record(step)
            self.tracks[tid] = tr

        self.n_expected_containers = len(self.tracks)
        bound_str = [(tr.tid, tr.color, np.round(tr.xy, 3).tolist()) for tr in self.tracks.values()]
        self.log(f"containers bound@{step}: N={len(self.tracks)} area={self.expected_area_cm2:.1f}cm2 | {bound_str}")

    def find_track_for_color(self, color: str) -> Optional[ContainerTrack]:
        col = canon_color(color)
        exact = [tr for tr in self.tracks.values() if tr.color is not None and canon_color(tr.color) == col]
        if exact:
            unpicked = [tr for tr in exact if not tr.ever_picked]
            return unpicked[0] if unpicked else exact[0]
        return None

    def is_scene_settled(self, min_still: int = 12) -> bool:
        return self.covered and self.still_streak >= min_still

    def health(self) -> dict:
        return {
            "started": self.covered,
            "n_tracks": len(self.tracks),
            "n_merges": len(self.merges),
            "merges": self.merges[-10:],
            "tracks": {
                str(tr.tid): {
                    "color": tr.color,
                    "miss": tr.miss,
                    "xy": np.round(tr.xy, 3).tolist(),
                    "v": np.round(tr.v, 3).tolist(),
                    "occ": tr.occluded_by,
                }
                for tr in self.tracks.values()
            },
        }
