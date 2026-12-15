"""Scene perception for RoboMME from the front RGB-D camera and its calibration.

No simulator state is read. The inputs are the benchmark's front RGB image, the front depth (int16
millimetres), the world-to-camera extrinsic (3x4, OpenCV convention) and the pinhole intrinsics. The
output is a region table: candidate regions (raised objects and flat table markers) with 3D extents in
the world frame, plus a numbered overlay image that the compile model can refer to.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field, asdict

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

K_DEFAULT = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])   # front camera intrinsics, pixels
TABLE_Z = 0.0          # table top in the world frame (checked against back-projected depth)
RAISED_MIN = 0.008     # metres above the table for a pixel to count as part of an object
ROBOT_X_MAX = -0.40    # world x behind which pixels belong to the robot base (its pixels sit at x <= -0.47;
                       # objects spawn down to x = -0.35, so the cut lies between the two)


def backproject(depth_mm: np.ndarray, extrinsic: np.ndarray, K: np.ndarray = K_DEFAULT) -> np.ndarray:
    """Back-project a depth image to per-pixel world coordinates.

    Args:
        depth_mm: Depth image in millimetres.
        extrinsic: World-to-camera extrinsic (3x4).
        K: Pinhole intrinsics.

    Returns:
        World coordinates in metres, shape (H, W, 3); NaN where the depth is invalid.
    """
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], axis=-1)
    R, t = extrinsic[:, :3], extrinsic[:, 3]
    world = (cam - t) @ R  # R^T (cam - t)
    world[d <= 0] = np.nan
    return world


def project(points: np.ndarray, extrinsic: np.ndarray, K: np.ndarray = K_DEFAULT) -> np.ndarray:
    """Project world points (..., 3), in metres, to image pixel coordinates (u, v), shape (..., 2)."""
    cam = np.asarray(points) @ extrinsic[:, :3].T + extrinsic[:, 3]
    return np.stack([K[0, 0] * cam[..., 0] / cam[..., 2] + K[0, 2],
                     K[1, 1] * cam[..., 1] / cam[..., 2] + K[1, 2]], axis=-1)


def colour_name(rgb) -> str:
    """Name the colour of an RGB triple (0-255) by HSV hue sector; low saturation gives white, grey or black."""
    r, g, b = [c / 255.0 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.22:
        return "white" if v > 0.75 else ("grey" if v > 0.3 else "black")
    deg = h * 360
    for limit, name in ((18, "red"), (45, "orange"), (70, "yellow"), (165, "green"), (200, "cyan"),
                        (260, "blue"), (300, "purple"), (340, "magenta"), (361, "red")):
        if deg < limit:
            return name
    return "red"


@dataclass
class Region:
    """One row of the region table: a raised object or a flat table marker seen by the front camera."""

    id: int
    kind: str                 # "raised" (stands above the table) or "flat" (marker on the table)
    colour: str
    rgb: list
    centre: list              # world xyz of the region centre (top-surface centre for raised regions)
    half_extent: list         # world half extents (x, y, z), metres
    top_z: float              # world z of the region top, metres
    pixel: list               # (u, v) centroid in the front image, pixels
    bbox: list                # (u0, v0, u1, v1), pixels
    n_pixels: int
    extra: dict = field(default_factory=dict)

    def to_json(self):
        """Return the region as a JSON-serialisable dict."""
        return asdict(self)


def detect_regions(rgb: np.ndarray, depth_mm: np.ndarray, extrinsic: np.ndarray, K: np.ndarray = K_DEFAULT,
                   min_pixels: int = 6) -> list[Region]:
    """Detect the raised objects and flat table markers in one front RGB-D frame.

    Raised regions are connected pixels more than RAISED_MIN above the table; flat regions are table
    pixels whose colour is not the table's wood tone. Touching or overlapping objects are split by colour
    class or by separate top faces.

    Args:
        rgb: Front RGB image.
        depth_mm: Front depth image, millimetres.
        extrinsic: World-to-camera extrinsic (3x4).
        K: Pinhole intrinsics.
        min_pixels: Smallest region kept, in pixels.

    Returns:
        Regions sorted by image row and then column, numbered from 1 in that order.
    """
    world = backproject(depth_mm, extrinsic, K)
    z = world[..., 2]
    valid = np.isfinite(z) & (world[..., 0] > ROBOT_X_MAX)
    img = rgb.astype(np.float64)
    table = valid & (np.abs(z - TABLE_Z) < 0.004)
    # The table is textured wood: a pixel is a flat marker if its colour is far from every table hue,
    # i.e. it is not in the orange/brown family (hue 10..45 deg with clear saturation).
    hsv = np.array(Image.fromarray(rgb).convert("HSV")).astype(np.float64)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    wood = (hue > 5) & (hue < 50) & (sat > 0.25)
    raised = valid & (z > TABLE_Z + RAISED_MIN)
    # Colour class per pixel: 0 = neutral (white/grey/black), otherwise a 60-degree hue sector.
    cls = np.where(sat < 0.22, 0, 1 + ((hue + 30) % 360 // 60)).astype(int)
    flat = table & ~wood
    regions: list[Region] = []
    for kind, mask in (("raised", raised), ("flat", flat)):
        mask = ndimage.binary_opening(mask, iterations=1) if kind == "flat" else mask
        labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
        parts = []
        for i in range(1, n + 1):
            m = labels == i
            if m.sum() < min_pixels:
                continue
            # Touching objects of different colours form one blob in the image; split tall blobs by colour
            # class. Low markers (rings of two colours) are kept whole.
            if kind == "raised" and np.nanquantile(z[m], 0.95) > 0.02:
                classes = np.unique(cls[m], return_counts=True)
                big = [c for c, k in zip(*classes) if k >= max(min_pixels, 0.15 * m.sum())]
                if len(big) > 1:
                    for c in big:
                        sub, k = ndimage.label(m & (cls == c), structure=np.ones((3, 3)))
                        parts.extend(sub == j for j in range(1, k + 1) if (sub == j).sum() >= min_pixels)
                    continue
            # Same-coloured objects that overlap in the image still have separate top faces; split a tall
            # blob whose top-face pixels form several image components and assign the rest by world xy.
            if kind == "raised" and np.nanquantile(z[m], 0.95) > 0.02:
                top_mask = m & (z > np.nanquantile(z[m], 0.95) - 0.008)
                tl, tk = ndimage.label(top_mask, structure=np.ones((3, 3)))
                tops = [tl == j for j in range(1, tk + 1) if (tl == j).sum() >= max(4, 0.08 * top_mask.sum())]
                if len(tops) > 1:
                    cents = np.array([world[t][:, :2].mean(0) for t in tops])
                    vs_, us_ = np.nonzero(m)
                    owner = np.argmin(np.linalg.norm(world[vs_, us_][:, None, :2] - cents[None], axis=-1), axis=1)
                    for j in range(len(tops)):
                        sub = np.zeros_like(m)
                        sub[vs_[owner == j], us_[owner == j]] = True
                        parts.append(sub)
                    continue
            parts.append(m)
        for m in parts:
            pts = world[m]
            vs, us = np.nonzero(m)
            mean_rgb = img[m].mean(0)
            # Name the colour from the most saturated quarter of pixels, since object edges mix with the table.
            sats = sat[m]
            core = img[m][sats >= np.quantile(sats, 0.75)].mean(0) if len(sats) >= 4 else mean_rgb
            top = float(np.quantile(pts[:, 2], 0.95)) if kind == "raised" else TABLE_Z
            # The camera sees the top and the near faces; the top face (highest pixels) gives the footprint.
            sel = pts[pts[:, 2] > top - 0.006] if kind == "raised" else pts
            lo, hi = sel[:, :2].min(0), sel[:, :2].max(0)
            centre = [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), top]
            half = [float((hi[0] - lo[0]) / 2), float((hi[1] - lo[1]) / 2), float(max(top - TABLE_Z, 0.0) / 2)]
            regions.append(Region(id=-1, kind=kind, colour=colour_name(core), rgb=[int(c) for c in core],
                                  centre=centre, half_extent=half, top_z=top,
                                  pixel=[float(us.mean()), float(vs.mean())],
                                  bbox=[int(us.min()), int(vs.min()), int(us.max()), int(vs.max())],
                                  n_pixels=int(m.sum())))
    regions.sort(key=lambda r: (r.pixel[1], r.pixel[0]))
    for n, r in enumerate(regions, start=1):
        r.id = n
    return regions


def overlay(rgb: np.ndarray, regions: list[Region], scale: int = 4) -> Image.Image:
    """Draw each region's box and id on an upscaled copy of the image (raised: yellow, flat: cyan)."""
    im = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    for r in regions:
        u0, v0, u1, v1 = [c * scale for c in r.bbox]
        colour = (255, 255, 0) if r.kind == "raised" else (0, 255, 255)
        draw.rectangle([u0 - 3, v0 - 3, u1 + scale + 3, v1 + scale + 3], outline=colour, width=2)
        draw.text((u1 + scale + 6, v0 - 6), str(r.id), fill=colour)
    return im


def describe(regions: list[Region]) -> str:
    """Format the region table as text, one line per region (the `regions.txt` given to the compile model)."""
    lines = ["id kind   colour  centre_xyz_m            half_extent_m          pixel"]
    for r in regions:
        lines.append(f"{r.id:<2} {r.kind:<6} {r.colour:<7} "
                     f"({r.centre[0]:+.3f},{r.centre[1]:+.3f},{r.centre[2]:+.3f})  "
                     f"({r.half_extent[0]:.3f},{r.half_extent[1]:.3f},{r.half_extent[2]:.3f})  "
                     f"({r.pixel[0]:.0f},{r.pixel[1]:.0f})")
    return "\n".join(lines)
