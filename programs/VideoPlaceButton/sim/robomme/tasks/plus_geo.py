"""Geometry-first objects from RGB-D for the RoboMME-Plus meta skill (shared module, `plus-shared-v1`).

Objects are found by depth, never by colour: the table plane is fitted from the depth of each view, every pixel gets
a height above that plane, and the heights go into a world-frame height map (4 mm cells). Connected cells above the
table are objects; touching objects are split (by separate height levels, erosion cores, colour classes, and
finally by the area of one object measured in the same frame). The robot is removed with its own kinematics (Panda
forward kinematics from the joint state, base offset calibrated from the measured TCP), not with simulator
segmentation. Tall components are static structures and dropped by default; large ones (receptacles, platforms,
fixtures) are kept and labelled `large` so the caller decides. Colour is only an attribute: hue / saturation /
value statistics and a name (white, grey and black included), optionally white-balanced on the robot's own white
links (coloured lights).

No simulator state is read. Inputs are what the method observes: RGB-D, camera calibration and robot state.

Main entry points:
    frame_from_h5(group) / frame_from_obs(o, cam)      -> Frame (one camera view + robot state)
    detect(frame, **params)                            -> Scene (objects, table plane, warnings)
    detect_views([front, wrist], **params)             -> Scene (detections of both views merged)
    detect_video(frames, **params)                     -> (scenes, GeoTracker)
    GeoTracker                                         -> simple multi-object tracker with health counters
    robot_points(q, eef=None) / robot_mask(world, q)   -> robot capsules and the pixels they cover

Every public function catches its own errors: on bad input it returns an empty Scene with a warning, never raises.
"""
from __future__ import annotations

import colorsys
import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

K_DEFAULT = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
BASE_DEFAULT = np.array([-0.615, 0.0, 0.0])      # Panda base in the world (checked against eef_state: exact)

DEFAULTS = dict(
    cell=0.004,             # m; height-map cell
    h_min=0.006,            # m; a cell this far above the table is part of an object
    x_range=(-0.44, 0.40),  # m; world area searched (the robot base, x < -0.47, is outside)
    y_range=(-0.45, 0.45),
    min_area=0.00008,       # m^2; smaller components are noise (5 cells)
    tall=0.12,              # m; components whose top is higher are static structures
    large=0.012,            # m^2; footprints larger than this are labelled `large` (receptacles, platforms, boxes)
    drop=("tall", "fragment"),  # kinds dropped from Scene.objects (kept in Scene.dropped)
    fragment=0.15,          # components smaller than this fraction of one object's measured area are fragments
    drop_xy=(),             # (xy, radius) discs whose components are dropped (caller-known fixtures)
    robot_margin=0.015,     # m; extra radius around the robot capsules
    split=True,             # split touching objects
    expected_area=None,     # m^2; area of one object if the caller knows it (else measured in the frame)
    solidity=0.85,          # a blob of several objects' area is split by area only if less convex than this
    level_gap=0.02,         # m; tops this far apart in height are different objects
    white_balance=False,    # scale RGB so the robot's own white links read neutral white (coloured or dim light)
    min_points=200,         # fewer valid table points: the plane falls back to z = 0 and a warning is set
)


# ----------------------------------------------------------------------------------------------- camera geometry
def backproject(depth_mm, extrinsic, K=None):
    """Per-pixel world xyz (H, W, 3) from depth in millimetres; NaN where the depth is invalid."""
    K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], axis=-1)
    E = np.asarray(extrinsic, dtype=float)
    world = (cam - E[:, 3]) @ E[:, :3]
    world[~(d > 0)] = np.nan
    return world


def project(points, extrinsic, K=None):
    """World points (..., 3) to pixels (..., 2) (u, v)."""
    K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
    E = np.asarray(extrinsic, dtype=float)
    cam = np.asarray(points, dtype=float) @ E[:, :3].T + E[:, 3]
    z = np.where(np.abs(cam[..., 2]) < 1e-9, 1e-9, cam[..., 2])
    return np.stack([K[0, 0] * cam[..., 0] / z + K[0, 2], K[1, 1] * cam[..., 1] / z + K[1, 2]], axis=-1)


# ----------------------------------------------------------------------------------------------- robot kinematics
_DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
       (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]


def _tf(a, d, al, th):
    ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def panda_fk(q):
    """Joint origins (9, 3) in the base frame (base, joints 1-7, flange) and the TCP pose (4x4, base frame)."""
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for (a, d, al), th in zip(_DH, np.asarray(q, dtype=float)[:7]):
        T = T @ _tf(a, d, al, th)
        pts.append(T[:3, 3].copy())
    T = T @ _tf(0, 0.107, 0, 0)
    pts.append(T[:3, 3].copy())
    T = T @ _tf(0, 0.1034, 0, -np.pi / 4)
    return np.array(pts), T


def robot_capsules(q, eef=None, finger=0.04, margin=0.015, base=None):
    """Capsules (p0, p1, radius, zmin) covering the arm, hand and fingers, in the world frame (a capsule only
    claims points above zmin).

    Args:
        q: 7 joint angles.
        eef: Measured TCP (x, y, z, ...) in the world; when given, the base offset is calibrated from it
            (world TCP minus FK TCP), so the capsules follow the robot's own measurement.
        finger: One finger's opening, m.
        margin: Extra radius, m.
        base: Base position in the world (default (-0.615, 0, 0)).
    """
    pts, T = panda_fk(q)
    off = np.asarray(BASE_DEFAULT if base is None else base, dtype=float)
    if eef is not None:
        e = np.asarray(eef, dtype=float)[:3]
        cand = e - T[:3, 3]
        if np.all(np.isfinite(cand)) and np.linalg.norm(cand - off) < 0.05:
            off = cand
    pts = pts + off
    tcp = T[:3, 3] + off
    R = T[:3, :3]
    ax_open, ax_out = R[:, 1], R[:, 2]          # finger opening axis, approach axis (flange -> TCP)
    flange = pts[-1]
    caps = []
    # arm links (joint origins of the DH chain); the forearm and wrist housings are bulky (measured on the demos:
    # unmasked link pixels up to 0.13 m from the joint-origin segments), so those radii are large but they only
    # apply above the hand (`zmin`), so that objects next to a low gripper are never masked by the arm capsules
    radii = [0.09, 0.09, 0.09, 0.13, 0.13, 0.13, 0.10]
    zmin = tcp[2] + 0.05
    for i in range(1, len(pts) - 1):
        caps.append((pts[i], pts[i + 1], radii[min(i - 1, len(radii) - 1)] + margin, zmin))
    caps.append((pts[0], pts[1], 0.10 + margin, -1.0))
    # hand body (with the wrist camera mount): a bar across the opening axis just below the flange
    hc = flange + 0.055 * ax_out
    caps.append((hc - 0.10 * ax_open, hc + 0.10 * ax_open, 0.055 + margin, -1.0))
    caps.append((flange - 0.03 * ax_out, flange + 0.06 * ax_out, 0.085 + margin, -1.0))
    # fingers: from the hand down to just past the TCP, at the measured opening
    w = float(np.clip(finger if finger is not None else 0.04, 0.0, 0.05))
    for s in (-1, 1):
        a = hc + s * (w + 0.008) * ax_open
        b = tcp + s * (w + 0.008) * ax_open + 0.005 * ax_out
        caps.append((a, b, 0.012 + margin, -1.0))
    return caps, tcp


def _capsule_mask(P, caps):
    """Boolean mask of points P (N, 3) inside any capsule."""
    m = np.zeros(len(P), dtype=bool)
    for cap in caps:
        a, b, r = cap[:3]
        zmin = cap[3] if len(cap) > 3 else -1.0
        ab = b - a
        L = float(ab @ ab)
        if L < 1e-12:
            d = np.linalg.norm(P - a, axis=1)
        else:
            t = np.clip(((P - a) @ ab) / L, 0.0, 1.0)
            d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        m |= (d < r) & (P[:, 2] > zmin)
    return m


def robot_mask(world, q, eef=None, finger=0.04, margin=0.015):
    """Pixels (H, W) whose back-projected point lies on the robot, from the robot's own state."""
    try:
        caps, _ = robot_capsules(q, eef, finger, margin)
        W = np.asarray(world, dtype=float)
        flat = W.reshape(-1, 3)
        ok = np.all(np.isfinite(flat), axis=1)
        m = np.zeros(len(flat), dtype=bool)
        if ok.any():
            m[ok] = _capsule_mask(flat[ok], caps)
        return m.reshape(W.shape[:2])
    except Exception:          # noqa: BLE001
        return np.zeros(np.asarray(world).shape[:2], dtype=bool)


def robot_points(q, eef=None, finger=0.04):
    """Joint origins and TCP of the robot in the world (for drawing or exclusion discs)."""
    caps, tcp = robot_capsules(q, eef, finger, 0.0)
    return np.array([c[0] for c in caps[:8]] + [tcp])


# ----------------------------------------------------------------------------------------------- data classes
@dataclass
class Frame:
    """One camera view with the robot state at that instant."""

    rgb: np.ndarray
    depth: np.ndarray
    extrinsic: np.ndarray
    K: np.ndarray = None
    q: np.ndarray = None           # 7 joint angles
    eef: np.ndarray = None         # measured TCP (x, y, z, roll, pitch, yaw)
    finger: float = 0.04           # one finger's opening, m
    cam: str = "front"
    step: int = 0


@dataclass
class GeoObject:
    id: int
    xy: list                 # world centre of the footprint, m
    top: float               # top height above the table, m (95th percentile)
    area: float              # footprint area, m^2 (cells seen)
    length: float            # extent along the major axis, m
    width: float             # extent along the minor axis, m
    yaw: float               # major-axis direction, rad
    shape: str               # box | round | elongated | irregular
    kind: str                # object | tall | large | fragment
    n_cells: int
    pixel: list              # (u, v) centroid in the image of its view
    bbox: list               # (u0, v0, u1, v1) in that image
    n_pixels: int
    colour: dict             # {"name", "rgb", "h", "s", "v", "achromatic"}
    cam: str = "front"
    split: str = ""          # how it was separated from touching objects ("" if it was alone)
    edge: bool = False       # touches the searched area's border or the robot mask (may be partly hidden)
    extra: dict = field(default_factory=dict)

    def to_json(self):
        d = asdict(self)
        return d


@dataclass
class Scene:
    objects: list
    dropped: list
    plane: tuple             # (a, b, c): table z = a x + b y + c
    plane_inliers: float     # fraction of searched points on the plane
    warnings: list
    cam: str = "front"
    step: int = 0
    labels: np.ndarray = None    # (H, W) int: object id per pixel (0: none), for rendering candidates
    robot: np.ndarray = None     # (H, W) bool: robot pixels
    heightmap: np.ndarray = None

    def count(self, kind="object"):
        return sum(1 for o in self.objects if kind is None or o.kind == kind)

    def by_id(self, i):
        for o in self.objects:
            if o.id == i:
                return o
        return None

    def summary(self):
        return {"cam": self.cam, "step": self.step, "n": len(self.objects), "dropped": len(self.dropped),
                "plane": [round(float(x), 4) for x in self.plane], "plane_inliers": round(self.plane_inliers, 3),
                "warnings": list(self.warnings),
                "objects": [{"id": o.id, "xy": [round(o.xy[0], 3), round(o.xy[1], 3)], "top": round(o.top, 3),
                             "area": round(o.area * 1e4, 2), "shape": o.shape, "kind": o.kind,
                             "colour": o.colour.get("name"), "split": o.split} for o in self.objects]}


def _empty(why, cam="front", step=0):
    return Scene([], [], (0.0, 0.0, 0.0), 0.0, [why], cam, step)


# ----------------------------------------------------------------------------------------------- frame adapters
def frame_from_h5(g, cam="front", step=0):
    """Frame from an H5 `timestep_<t>` group (obs/...)."""
    o = g["obs"] if "obs" in g else g
    K = None
    gs = o.get("gripper_state") if hasattr(o, "get") else None
    finger = float(np.asarray(gs[()]).ravel()[0]) if gs is not None else 0.04
    return Frame(rgb=np.asarray(o[f"{cam}_rgb"][()]), depth=np.asarray(o[f"{cam}_depth"][()]),
                 extrinsic=np.asarray(o[f"{cam}_camera_extrinsic"][()], dtype=float), K=K,
                 q=np.asarray(o["joint_state"][()], dtype=float), eef=np.asarray(o["eef_state"][()], dtype=float),
                 finger=finger, cam=cam, step=step)


def frame_from_obs(o, cam="front"):
    """Frame from the runtime's StepObs (front: rgb/depth/extrinsic; wrist: wrist/wrist_depth/...)."""
    eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
    if cam == "wrist":
        return Frame(rgb=o.wrist, depth=o.wrist_depth, extrinsic=o.wrist_extrinsic, K=o.wrist_K, q=o.q, eef=eef,
                     finger=getattr(o, "finger", 0.04), cam="wrist", step=getattr(o, "step", 0))
    return Frame(rgb=o.rgb, depth=o.depth, extrinsic=o.extrinsic, K=None, q=o.q, eef=eef,
                 finger=getattr(o, "finger", 0.04), cam="front", step=getattr(o, "step", 0))


# ----------------------------------------------------------------------------------------------- colour
_HUES = ((15, "red"), (40, "orange"), (68, "yellow"), (160, "green"), (195, "cyan"), (255, "blue"),
         (290, "purple"), (330, "magenta"), (361, "red"))


def colour_name(rgb):
    """Name an RGB triple (0-255): hue sector, or white / grey / black when unsaturated."""
    r, g, b = [float(c) / 255.0 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.18:
        return "black"
    if s < 0.20 or (v < 0.35 and s < 0.35):
        return "white" if v > 0.78 else ("grey" if v > 0.3 else "black")
    deg = h * 360
    for lim, name in _HUES:
        if deg < lim:
            return name
    return "red"


# brightness of the robot's white links under the demos' normal light (70th-percentile robot pixels; measured on the
# Plus demos: front 163-166, wrist 200-209)
WHITE_REF = {"front": 165.0, "wrist": 203.0}


def robot_white_gain(rgb, rmask, ref=180.0):
    """Per-channel gain that makes the robot's bright (white) link pixels neutral; None when unreliable."""
    try:
        px = np.asarray(rgb, dtype=float)[rmask]
        if len(px) < 80:
            return None
        lum = px.mean(1)
        sel = px[lum > np.quantile(lum, 0.7)]
        if len(sel) < 30 or sel.mean() < 60:
            return None
        m = sel.mean(0)
        g = float(ref) / np.maximum(m, 1.0)         # white balance and exposure: the robot's white reads `ref`
        return np.clip(g, 0.4, 3.0)
    except Exception:          # noqa: BLE001
        return None


def colour_stats(rgb_px):
    """Colour attribute of an object from its pixels (N, 3): name from the most saturated half, HSV stats."""
    px = np.asarray(rgb_px, dtype=float).reshape(-1, 3)
    if len(px) == 0:
        return {"name": "unknown", "rgb": [0, 0, 0], "h": 0.0, "s": 0.0, "v": 0.0, "achromatic": True}
    mx, mn = px.max(1), px.min(1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    val = mx / 255.0
    core = px[sat >= np.quantile(sat, 0.5)] if len(px) >= 4 else px
    med = np.median(core, axis=0)
    h, s, v = colorsys.rgb_to_hsv(*(med / 255.0))
    # circular hue mean weighted by saturation
    hh = np.array([colorsys.rgb_to_hsv(*(p / 255.0))[0] for p in core[:400]])
    ww = np.array([colorsys.rgb_to_hsv(*(p / 255.0))[1] for p in core[:400]]) + 1e-3
    hm = math.atan2(float((ww * np.sin(2 * np.pi * hh)).sum()), float((ww * np.cos(2 * np.pi * hh)).sum()))
    name = colour_name(med)
    return {"name": name, "rgb": [int(x) for x in med], "h": round((hm / (2 * np.pi)) % 1.0 * 360, 1),
            "s": round(float(np.median(sat)), 3), "v": round(float(np.median(val)), 3),
            "achromatic": name in ("white", "grey", "black")}


def _colour_class(rgb):
    """Per-pixel colour class: 0 achromatic, 1-6 hue sectors of 60 degrees."""
    x = np.asarray(rgb, dtype=float) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return np.where((s < 0.25) | (mx < 0.2), 0, 1 + ((h + 30) % 360 // 60)).astype(int)


# ----------------------------------------------------------------------------------------------- table plane
def fit_table(world, valid, min_points=200):
    """Table plane z = a x + b y + c from the low points: z-histogram mode near the bottom, then least squares
    on inliers within 3 mm (twice). Returns ((a, b, c), inlier fraction, warning or None)."""
    P = world[valid]
    if len(P) < min_points:
        return (0.0, 0.0, 0.0), 0.0, f"too few points for the table plane ({len(P)}); z = 0 assumed"
    z = P[:, 2]
    zz = z[(z > -0.08) & (z < 0.08)]
    if len(zz) < min_points:
        return (0.0, 0.0, 0.0), 0.0, "no table-height points; z = 0 assumed"
    hist, edges = np.histogram(zz, bins=np.arange(-0.08, 0.0801, 0.002))
    # the table is the lowest strong peak (a raised platform or many objects must not win)
    strong = np.nonzero(hist >= 0.25 * hist.max())[0]
    k = int(strong[0])
    while k + 1 < len(hist) and hist[k + 1] > hist[k]:
        k += 1
    z0 = 0.5 * (edges[k] + edges[k + 1])
    coef = np.array([0.0, 0.0, z0])
    inl = np.abs(z - z0) < 0.004
    for _ in range(2):
        A = np.c_[P[inl, 0], P[inl, 1], np.ones(inl.sum())]
        if len(A) < 50:
            break
        coef, *_ = np.linalg.lstsq(A, P[inl, 2], rcond=None)
        res = P[:, 2] - (coef[0] * P[:, 0] + coef[1] * P[:, 1] + coef[2])
        inl = np.abs(res) < 0.003
    warn = None
    if abs(coef[0]) > 0.05 or abs(coef[1]) > 0.05 or abs(coef[2]) > 0.05:
        warn = f"table plane implausible {np.round(coef, 3).tolist()}; z = 0 assumed"
        coef = np.array([0.0, 0.0, 0.0])
    return tuple(float(c) for c in coef), float(inl.mean()), warn


# ----------------------------------------------------------------------------------------------- detection
def _merge_params(kw):
    p = dict(DEFAULTS)
    for k, v in kw.items():
        if k in p:
            p[k] = v
    return p


def detect(frame, **kw):
    """Objects in one camera view (see the module docstring). Never raises: returns an empty Scene with a warning."""
    cam = getattr(frame, "cam", "front")
    step = getattr(frame, "step", 0)
    try:
        return _detect(frame, _merge_params(kw))
    except Exception as exc:          # noqa: BLE001
        return _empty(f"detect failed: {exc!r}", cam, step)


def _detect(fr, p):
    cam, step = fr.cam, fr.step
    if fr.depth is None or fr.extrinsic is None:
        return _empty("no depth or extrinsic", cam, step)
    depth = np.asarray(fr.depth).squeeze()
    if depth.ndim != 2 or depth.size == 0:
        return _empty(f"bad depth shape {np.asarray(fr.depth).shape}", cam, step)
    rgb = None if fr.rgb is None else np.asarray(fr.rgb)
    if rgb is not None and rgb.shape[:2] != depth.shape:
        rgb = None
    H, W = depth.shape
    world = backproject(depth, fr.extrinsic, fr.K)
    warnings = []
    fin = np.all(np.isfinite(world), axis=-1)
    x0, x1 = p["x_range"]
    y0, y1 = p["y_range"]
    inside = fin & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
    rmask = np.zeros((H, W), dtype=bool)
    if fr.q is not None and len(np.asarray(fr.q).ravel()) >= 7:
        rmask = robot_mask(world, np.asarray(fr.q).ravel()[:7], fr.eef, fr.finger, p["robot_margin"])
    else:
        warnings.append("no joint state: robot not masked")
    valid = inside & ~rmask
    plane, inl, w = fit_table(world, valid & (world[..., 2] < 0.08), p["min_points"])
    if w:
        warnings.append(w)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    # depth noise: measured on the table itself (robust spread of the plane residual); noisy depth is median
    # filtered and the height threshold rises to 4 sigma (simulated depth is exact; real sensors are not)
    hmin = p["h_min"]
    tab = valid & (np.abs(h) < 0.01)
    if tab.sum() > 100:
        r = h[tab]
        sig = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        if sig > 0.0012:
            dm = ndimage.median_filter(np.where(depth > 0, depth, 0).astype(np.float64), size=3)
            world = backproject(np.where(depth > 0, dm, 0), fr.extrinsic, fr.K)
            fin = np.all(np.isfinite(world), axis=-1)
            inside = fin & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
            valid = inside & ~rmask
            plane, inl, _ = fit_table(world, valid & (world[..., 2] < 0.08), p["min_points"])
            h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
            r2 = h[valid & (np.abs(h) < 0.01)]
            sig2 = 1.4826 * float(np.median(np.abs(r2 - np.median(r2)))) if len(r2) > 100 else sig
            hmin = max(hmin, 4 * sig2)
            warnings.append(f"noisy depth (table sigma {sig * 1000:.1f} mm): median filtered, h_min {hmin * 1000:.1f} mm")
    p = dict(p, h_min=hmin)
    if rgb is not None and p["white_balance"]:
        g = robot_white_gain(rgb, rmask & fin, WHITE_REF.get(cam, 180.0))
        if g is not None:
            rgb = np.clip(rgb.astype(float) * g, 0, 255).astype(np.uint8)
    cls = _colour_class(rgb) if rgb is not None else np.zeros((H, W), dtype=int)

    # height map in world cells: max height, and which cells were seen
    c = p["cell"]
    nx, ny = int(round((x1 - x0) / c)), int(round((y1 - y0) / c))
    wx, wy = np.nan_to_num(world[..., 0], nan=x0), np.nan_to_num(world[..., 1], nan=y0)
    ix = np.clip(((wx - x0) / c).astype(int), 0, nx - 1)
    iy = np.clip(((wy - y0) / c).astype(int), 0, ny - 1)
    ix = np.where(valid, ix, 0)
    iy = np.where(valid, iy, 0)
    hmap = np.full((nx, ny), -1.0)
    seen = np.zeros((nx, ny), dtype=bool)
    vi = np.nonzero(valid)
    np.maximum.at(hmap, (ix[vi], iy[vi]), h[vi])
    seen[ix[vi], iy[vi]] = True
    # unseen cells between seen ones (pixel / cell aliasing, a few px of depth dropout) take the mean of their seen
    # neighbours when those lie on both sides; true occlusion shadows (wide unseen areas) stay unseen
    k3 = np.ones((3, 3))
    nb_n = ndimage.convolve(seen.astype(float), k3, mode="constant")
    nb_s = ndimage.convolve(np.where(seen, hmap, 0.0), k3, mode="constant")
    opp = (np.roll(seen, 1, 0) & np.roll(seen, -1, 0)) | (np.roll(seen, 1, 1) & np.roll(seen, -1, 1))
    fill = ~seen & opp & (nb_n >= 2)
    hmap[fill] = nb_s[fill] / nb_n[fill]
    seen = seen | fill
    # robot cells (for the `edge` flag): cells under robot pixels that are near the table
    rob_cells = np.zeros((nx, ny), dtype=bool)
    ri = np.nonzero(rmask & inside)
    if len(ri[0]):
        rob_cells[np.clip(((world[ri][:, 0] - x0) / c).astype(int), 0, nx - 1),
                  np.clip(((world[ri][:, 1] - y0) / c).astype(int), 0, ny - 1)] = True
        rob_cells = ndimage.binary_dilation(rob_cells, iterations=2)
    occ = hmap > hmin
    # unseen cells enclosed by object cells (gaps between the faces seen from an angle) belong to the object
    occ = occ | (ndimage.binary_closing(occ) & ~seen)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    min_cells = max(3, int(p["min_area"] / c ** 2))

    # pixel -> cell lookup for colours and image boxes
    pix_cell = np.full((H, W), -1, dtype=np.int64)
    pix_cell[vi] = ix[vi] * ny + iy[vi]
    obj_pix = valid & (h > 0.5 * hmin)

    comps = []
    for i in range(1, n + 1):
        m = lab == i
        nc = int(m.sum())
        if nc < min_cells:
            continue
        comps.append(m)
    # one object's area in this frame: median of compact, isolated, ordinary components
    areas = [cm.sum() * c * c for cm in comps]
    a1 = p["expected_area"]
    if not a1:
        small = [a for a, cm in zip(areas, comps) if a < p["large"] and hmap[cm].max() < p["tall"]]
        a1 = float(np.median(small)) if len(small) >= 3 else None
    parts = []
    for cm in comps:
        subs = _split(cm, hmap, cls, pix_cell, ny, a1, p) if p["split"] else [(cm, "")]
        parts.extend(_absorb_fragments(subs, a1, c))

    objs, dropped = [], []
    labels = np.zeros((H, W), dtype=np.int32)
    cell_ids = np.zeros((nx, ny), dtype=np.int32)
    for k, (m, how) in enumerate(parts, start=1):
        cell_ids[m] = k
    pix_obj = np.zeros((H, W), dtype=np.int32)
    ok_pix = obj_pix & (pix_cell >= 0)
    pix_obj[ok_pix] = cell_ids.ravel()[pix_cell[ok_pix]]
    for k, (m, how) in enumerate(parts, start=1):
        cells = np.argwhere(m)
        xy_c = (cells + 0.5) * c + np.array([x0, y0])
        hs = hmap[m]
        hs = hs[hs > 0]
        top = float(np.quantile(hs, 0.95)) if len(hs) else 0.0
        area = len(cells) * c * c
        cen = xy_c.mean(0)
        if len(xy_c) >= 3:
            cov = np.cov((xy_c - cen).T) + np.eye(2) * 1e-9
            ev, evec = np.linalg.eigh(cov)
            major = evec[:, 1]
            proj1 = (xy_c - cen) @ major
            proj2 = (xy_c - cen) @ evec[:, 0]
            L = float(proj1.max() - proj1.min() + c)
            Wd = float(proj2.max() - proj2.min() + c)
            yaw = float(math.atan2(major[1], major[0]))
        else:
            L = Wd = c * max(1, len(xy_c))
            yaw = 0.0
        fill = area / max(L * Wd, 1e-9)
        ratio = L / max(Wd, 1e-9)
        if ratio > 2.2:
            shape = "elongated"
        elif fill >= 0.78:
            shape = "box"
        elif ratio < 1.4 and fill >= 0.6:
            shape = "round"
        else:
            shape = "irregular"
        kind = "tall" if top > p["tall"] else ("large" if area > p["large"] else "object")
        if kind == "object" and a1 and area < p["fragment"] * a1:
            kind = "fragment"          # a sliver next to the robot mask or the image border, not an object
        pm = pix_obj == k
        vs, us = np.nonzero(pm)
        if len(us):
            pixel = [float(us.mean()), float(vs.mean())]
            bbox = [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())]
        else:
            uv = project(np.array([cen[0], cen[1], top]), fr.extrinsic, fr.K)
            pixel = [float(uv[0]), float(uv[1])]
            bbox = [int(uv[0]) - 2, int(uv[1]) - 2, int(uv[0]) + 2, int(uv[1]) + 2]
        if rgb is not None and len(us):
            # top-face pixels first (sides are darker), all object pixels if few
            hp = h[pm]
            sel = hp > max(0.5 * hmin, 0.6 * top)
            px = rgb[pm][sel] if sel.sum() >= 4 else rgb[pm]
            col = colour_stats(px)
        else:
            col = colour_stats(np.zeros((0, 3)))
        border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        near_robot = bool((ndimage.binary_dilation(m) & rob_cells).any())
        o = GeoObject(id=0, xy=[float(cen[0]), float(cen[1])], top=top, area=area, length=L, width=Wd, yaw=yaw,
                      shape=shape, kind=kind, n_cells=len(cells), pixel=pixel, bbox=bbox, n_pixels=int(len(us)),
                      colour=col, cam=cam, split=how, edge=border or near_robot,
                      extra={"fill": round(fill, 3), "near_robot": near_robot, "_k": k})
        drop = o.kind in tuple(p["drop"] or ())
        for dxy, rad in (p["drop_xy"] or ()):
            if np.linalg.norm(np.asarray(o.xy) - np.asarray(dxy)[:2]) < rad:
                drop = True
        (dropped if drop else objs).append(o)
    # number objects in image order (row, then column) of their view
    objs.sort(key=lambda o: (round(o.pixel[1] / 8), o.pixel[0]))
    for i, o in enumerate(objs, start=1):
        o.id = i
        labels[pix_obj == o.extra.pop("_k")] = i
    for o in dropped:
        o.extra.pop("_k", None)
    if inl < 0.15:
        warnings.append(f"few table points on the plane ({inl:.2f})")
    return Scene(objs, dropped, plane, inl, warnings, cam, step, labels, rmask, hmap)


def _split(m, hmap, cls, pix_cell, ny, a1, p):
    """Split one component of touching objects. Returns [(cells mask, how)]."""
    c = p["cell"]
    area = m.sum() * c * c
    hs = hmap[m]
    if area > p["large"] * 1.5 or hs.max() > p["tall"]:
        return [(m, "")]
    # a hollow object (a receptacle's rim around an unseen or low floor) is one object
    if ndimage.binary_fill_holes(m).sum() > 1.15 * m.sum():
        return [(m, "")]
    # 1) separate height levels: a low object against a taller one (a small object beside a tall one)
    top = np.quantile(hs, 0.95)
    if top > 2 * p["level_gap"]:
        hi = m & (hmap > top - p["level_gap"])
        lo = m & ~hi & (hmap > p["h_min"])
        lo = ndimage.binary_opening(lo)
        hl, hn = ndimage.label(hi, structure=np.ones((3, 3)))
        ll, ln = ndimage.label(lo, structure=np.ones((3, 3)))
        big_lo = [ll == j for j in range(1, ln + 1) if (ll == j).sum() * c * c >= max(p["min_area"], 0.25 * (a1 or 0))]
        if big_lo and hn >= 1 and hi.sum() * c * c >= p["min_area"]:
            # a low part only counts as its own object when its top is flat (a lower top face), not a slope
            # (a ledge or rim of the same object sits at >= 60% of its top: not split)
            flat_lo = [b for b in big_lo if np.std(hmap[b]) < 0.006 and hmap[b].max() < top - p["level_gap"]
                       and np.quantile(hmap[b], 0.9) < 0.6 * top and not _inside(b, hi)
                       and not _inside(hi, b)]        # (nor a cap standing on a pedestal)
            if flat_lo:
                out = []
                rest = m.copy()
                for b in flat_lo:
                    rest &= ~b
                    out.append((b, "level"))
                return [(r, how or "level") for r, how in _split(rest, hmap, cls, pix_cell, ny, a1, p)] + out \
                    if rest.sum() >= 3 else out
    # 2) erosion cores: a narrow neck between objects
    for it in (1, 2):
        er = ndimage.binary_erosion(m, iterations=it)
        el, en = ndimage.label(er, structure=np.ones((3, 3)))
        if en >= 2:
            sizes = ndimage.sum(er, el, range(1, en + 1))
            cores = [j + 1 for j, s in enumerate(sizes) if s >= max(2, 0.15 * max(sizes))]
            if len(cores) >= 2:
                parts = _assign(m, [el == j for j in cores], "neck")
                # every piece must be a plausible object (concave shapes have necks of their own)
                floor = 0.5 * a1 if a1 else 0.3 * max(pm.sum() * c * c for pm, _ in parts)
                if len(parts) >= 2 and all(pm.sum() * c * c >= floor for pm, _ in parts):
                    return parts
    # 3) colour classes of the pixels on its cells (touching objects of different colours)
    cells = np.argwhere(m)
    flat_idx = cells[:, 0] * ny + cells[:, 1]
    pc = pix_cell.ravel()
    sel = np.isin(pc, flat_idx)
    if sel.sum() >= 12 and a1 and area > 1.4 * a1:      # (two-tone single objects stay whole)
        ccls = cls.ravel()[sel]
        vals, cnt = np.unique(ccls, return_counts=True)
        big = [v for v, k in zip(vals, cnt) if v != 0 and k >= max(6, 0.2 * sel.sum())]
        if len(big) >= 2:
            cell_of = pc[sel]
            masks = []
            for v in big:
                cm = np.zeros_like(m)
                ids = np.unique(cell_of[ccls == v])
                cm[ids // ny, ids % ny] = True
                cm &= m
                cm = ndimage.binary_opening(cm) if cm.sum() > 12 else cm
                if cm.sum() >= 3:
                    masks.append(cm)
            if len(masks) >= 2:
                return _assign(m, masks, "colour")
    # 4) separate top faces: touching objects of one colour still show one plateau each
    if top > 2 * p["h_min"]:
        tm = m & (hmap > 0.8 * top)
        tl, tn = ndimage.label(tm, structure=np.ones((3, 3)))
        cores = [tl == j for j in range(1, tn + 1)
                 if (tl == j).sum() * c * c >= max(p["min_area"], 0.25 * (a1 or 0))
                 and ndimage.binary_erosion(tl == j).any()]
        if len(cores) >= 2:
            parts = _assign(m, cores, "tops")
            floor = 0.5 * a1 if a1 else 0.3 * max(pm.sum() * c * c for pm, _ in parts)
            if len(parts) >= 2 and all(pm.sum() * c * c >= floor for pm, _ in parts) and \
                    _saddle(m, cores, hmap, top) < 0.7 * top:
                return parts
    # 5) area: k objects of the caller's expected single-object area (opt-in: `expected_area`)
    a1 = p["expected_area"]
    if a1 and area > 1.7 * a1 and _solidity(m) < p["solidity"]:
        k = int(area / a1 + 0.3)
        if 2 <= k <= 8:
            pts = cells.astype(float)
            cen = [pts[0]]
            for _ in range(k - 1):
                d = np.min(np.linalg.norm(pts[:, None] - np.array(cen)[None], axis=2), axis=1)
                cen.append(pts[int(np.argmax(d))])
            cen = np.array(cen)
            for _ in range(12):
                a = np.argmin(np.linalg.norm(pts[:, None] - cen[None], axis=2), axis=1)
                cen = np.array([pts[a == j].mean(0) if (a == j).any() else cen[j] for j in range(k)])
            out = []
            for j in range(k):
                sm = np.zeros_like(m)
                sm[cells[a == j, 0], cells[a == j, 1]] = True
                if sm.sum() >= 3:
                    out.append((sm, "area"))
            if len(out) >= 2:
                return out
    return [(m, "")]


def _saddle(m, cores, hmap, top):
    """Highest height at which every top core is still connected to another one within `m` (low: the tops are
    separated by a real gap, so they are different objects; high: one object with a dented top)."""
    for thr in np.linspace(0.8 * top, 0.2 * top, 13):
        lab, _ = ndimage.label(m & (hmap > thr), structure=np.ones((3, 3)))
        ids = [set(np.unique(lab[k])) - {0} for k in cores]
        if all(any(ids[i] & ids[j] for j in range(len(cores)) if j != i) for i in range(len(cores))):
            return float(thr)
    return 0.0


def _inside(lo, hi, frac=0.5):
    """Whether most of `lo` lies inside the convex hull of `hi` (a receptacle floor inside its rim)."""
    try:
        from scipy.spatial import Delaunay
        H = np.argwhere(hi).astype(float)
        if len(H) < 4:
            return False
        L = np.argwhere(lo).astype(float)
        return bool((Delaunay(H).find_simplex(L) >= 0).mean() > frac)
    except Exception:          # noqa: BLE001
        return False


def _solidity(m):
    """Footprint area over its convex hull area (1 for convex shapes; touching objects leave notches)."""
    try:
        from scipy.spatial import ConvexHull
        cells = np.argwhere(m).astype(float)
        if len(cells) < 4:
            return 1.0
        corners = np.concatenate([cells + d for d in ((0, 0), (0, 1), (1, 0), (1, 1))])
        return float(len(cells) / max(ConvexHull(corners).volume, 1e-9))
    except Exception:          # noqa: BLE001
        return 1.0


def _absorb_fragments(subs, a1, c):
    """Pieces of a split smaller than 30% of one object (or of the largest piece) rejoin their largest neighbour."""
    if len(subs) < 2:
        return subs
    ref = 0.3 * (a1 if a1 else max(m.sum() for m, _ in subs) * c * c)
    keep = [(m.copy(), h) for m, h in subs if m.sum() * c * c >= ref]
    if not keep:
        u = subs[0][0].copy()
        for m, _ in subs[1:]:
            u |= m
        return [(u, "")]
    for m, _ in subs:
        if m.sum() * c * c >= ref:
            continue
        grown = ndimage.binary_dilation(m, iterations=2)
        best = max(range(len(keep)), key=lambda j: (grown & keep[j][0]).sum())
        keep[best] = (keep[best][0] | m, keep[best][1])
    if len(keep) == 1:
        return [(keep[0][0], "")]
    return keep


def _assign(m, cores, how):
    """Grow cores back over the component: each cell goes to the nearest core."""
    cells = np.argwhere(m)
    cc = [np.argwhere(k) for k in cores]
    d = np.stack([np.min(np.linalg.norm(cells[:, None] - x[None], axis=2), axis=1) for x in cc], axis=1)
    a = np.argmin(d, axis=1)
    out = []
    for j in range(len(cores)):
        sm = np.zeros_like(m)
        sm[cells[a == j, 0], cells[a == j, 1]] = True
        if sm.sum() >= 3:
            out.append((sm, how))
    return out or [(m, "")]


# ----------------------------------------------------------------------------------------------- views and video
def detect_views(frames, merge_dist=0.02, prefer="wrist", **kw):
    """Detect in several views of the same instant and merge detections closer than `merge_dist` (the preferred
    camera's detection is kept). Returns a Scene whose objects carry `extra['views']`; labels/robot are those of
    the first frame."""
    try:
        scenes = [detect(f, **kw) for f in frames if f is not None]
        if not scenes:
            return _empty("no views")
        order = sorted(range(len(scenes)), key=lambda i: 0 if scenes[i].cam == prefer else 1)
        out, warns = [], []
        for i in order:
            s = scenes[i]
            warns += [f"{s.cam}: {w}" for w in s.warnings]
            for o in s.objects:
                near = [u for u in out if np.linalg.norm(np.asarray(u.xy) - np.asarray(o.xy)) < merge_dist]
                if near:
                    near[0].extra.setdefault("views", [near[0].cam])
                    near[0].extra["views"].append(o.cam)
                    continue
                o2 = GeoObject(**{**asdict(o), "extra": dict(o.extra, views=[o.cam])})
                out.append(o2)
        base = scenes[0]
        for i, o in enumerate(out, start=1):
            o.extra["view_id"] = o.id
            o.id = i
        return Scene(out, sum((s.dropped for s in scenes), []), base.plane, base.plane_inliers, warns, "multi",
                     base.step, None, base.robot, None)
    except Exception as exc:          # noqa: BLE001
        return _empty(f"detect_views failed: {exc!r}")


class GeoTracker:
    """Simple tracker over per-frame objects: Hungarian assignment on xy with a gate that grows while unseen,
    constant-velocity prediction, coasting. Health counters (for evidence_check.tracker_health): started, merges
    (two tracks competing for one detection), births after the start, unseen steps per track.

    Hooks: `on_birth(track)`, `on_lost(track)` callables; `observe(scene)` returns {track_id: object}.
    """

    def __init__(self, gate=0.03, gate_grow=0.004, gate_max=0.10, lost_after=30, match_colour=True,
                 on_birth=None, on_lost=None):
        self.gate, self.gate_grow, self.gate_max = gate, gate_grow, gate_max
        self.lost_after = lost_after
        self.match_colour = match_colour
        self.on_birth, self.on_lost = on_birth, on_lost
        self.tracks = {}
        self.next_id = 1
        self.started = False
        self.frames = 0
        self.births_after_start = 0
        self.merges = []
        self.counts = []

    def _new(self, o, step):
        t = {"id": self.next_id, "xy": np.asarray(o.xy, dtype=float), "vel": np.zeros(2), "miss": 0, "seen": 1,
             "first": step, "last": step, "colour": o.colour.get("name"), "top": o.top, "area": o.area,
             "start_xy": np.asarray(o.xy, dtype=float), "max_disp": 0.0, "hist": [(step, list(map(float, o.xy)))]}
        self.tracks[self.next_id] = t
        self.next_id += 1
        if self.started:
            self.births_after_start += 1
        if self.on_birth:
            try:
                self.on_birth(t)
            except Exception:          # noqa: BLE001
                pass
        return t

    def observe(self, scene, step=None):
        try:
            return self._observe(scene, scene.step if step is None else step)
        except Exception:          # noqa: BLE001
            return {}

    def _observe(self, scene, step):
        objs = [o for o in scene.objects if o.kind == "object"]
        self.counts.append(len(objs))
        self.frames += 1
        ids = [i for i, t in self.tracks.items() if t["miss"] <= 10 * self.lost_after]
        out = {}
        if not self.tracks:
            for o in objs:
                out[self._new(o, step)["id"]] = o
            self.started = bool(objs)
            return out
        P = np.array([self.tracks[i]["xy"] + self.tracks[i]["vel"] for i in ids]) if ids else np.zeros((0, 2))
        D = np.array([o.xy for o in objs]) if objs else np.zeros((0, 2))
        used_t, used_d = set(), set()
        if len(P) and len(D):
            C = np.linalg.norm(P[:, None] - D[None], axis=2)
            if self.match_colour:
                for a, i in enumerate(ids):
                    for b, o in enumerate(objs):
                        if self.tracks[i]["colour"] != o.colour.get("name"):
                            C[a, b] += 0.01
            r, cidx = linear_sum_assignment(C)
            for a, b in zip(r, cidx):
                t = self.tracks[ids[a]]
                g = min(self.gate + self.gate_grow * t["miss"], self.gate_max)
                if C[a, b] < g:
                    rivals = [ids[k] for k in range(len(ids)) if k != a and C[k, b] < g * 0.6 and k not in used_t]
                    if rivals and self.tracks[ids[a]]["miss"] > 0:
                        self.merges.append((step, [ids[a]] + rivals))
                    new = np.asarray(objs[b].xy, dtype=float)
                    t["vel"] = 0.5 * t["vel"] + 0.5 * (new - t["xy"]) / max(1, t["miss"] + 1)
                    t["xy"] = new
                    t["miss"] = 0
                    t["seen"] += 1
                    t["last"] = step
                    t["max_disp"] = max(t["max_disp"], float(np.linalg.norm(new - t["start_xy"])))
                    t["hist"].append((step, list(map(float, new))))
                    if len(t["hist"]) > 400:
                        t["hist"] = t["hist"][-400:]
                    used_t.add(a)
                    used_d.add(b)
                    out[t["id"]] = objs[b]
        for a, i in enumerate(ids):
            if a not in used_t:
                t = self.tracks[i]
                t["xy"] = t["xy"] + (t["vel"] if t["miss"] < 10 else 0)
                t["vel"] *= 0.8
                t["miss"] += 1
                if t["miss"] == self.lost_after and self.on_lost:
                    try:
                        self.on_lost(t)
                    except Exception:          # noqa: BLE001
                        pass
        for b, o in enumerate(objs):
            if b not in used_d:
                out[self._new(o, step)["id"]] = o
        return out

    def persistent(self, min_frac=0.9, max_disp=0.01):
        """Track ids present in at least `min_frac` of the frames that never moved more than `max_disp` (static
        structures over a video: fixtures, tall structures, receptacles)."""
        n = max(1, self.frames)
        return [i for i, t in self.tracks.items() if t["seen"] >= min_frac * n and t["max_disp"] <= max_disp]

    def health(self):
        lost = [i for i, t in self.tracks.items() if t["miss"] >= self.lost_after]
        return {"started": self.started, "frames": self.frames, "tracks": len(self.tracks),
                "births_after_start": self.births_after_start, "merges": len(self.merges),
                "lost": lost, "unseen": {i: t["miss"] for i, t in self.tracks.items() if t["miss"] > 0},
                "count_median": float(np.median(self.counts)) if self.counts else 0.0}


def detect_video(frames, tracker=None, **kw):
    """Detect every frame (a list of Frame) and track the objects. Returns (scenes, tracker)."""
    tr = tracker or GeoTracker()
    scenes = []
    for f in frames or []:
        s = detect(f, **kw)
        tr.observe(s)
        scenes.append(s)
    return scenes, tr


# ----------------------------------------------------------------------------------------------- rendering
def draw_candidates(rgb, objects, scale=3, colour=(255, 255, 0), labels=None):
    """Upscaled copy of `rgb` with each object's box and number (PIL image). `objects`: GeoObject list or dicts
    with `id` and `bbox`; numbers are drawn on a dark tag so they read on any background."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((rgb.shape[1] * scale, rgb.shape[0] * scale),
                                                                 Image.NEAREST)
    d = ImageDraw.Draw(im)
    for o in objects:
        oid = o["id"] if isinstance(o, dict) else o.id
        bb = o["bbox"] if isinstance(o, dict) else o.bbox
        u0, v0, u1, v1 = [int(x * scale) for x in bb]
        d.rectangle([u0 - 2, v0 - 2, u1 + scale + 2, v1 + scale + 2], outline=colour, width=2)
        tx, ty = u1 + scale + 3, max(0, v0 - 4)
        txt = str(oid)
        d.rectangle([tx - 1, ty - 1, tx + 7 * len(txt) + 2, ty + 11], fill=(0, 0, 0))
        d.text((tx, ty), txt, fill=colour)
    return im
