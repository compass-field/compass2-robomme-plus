#!/usr/bin/env python3
"""RouteStick Plus evidence: scene layout from one RGB-D view, stick length, and the route of the conditioning video.

Only observations are read (RGB-D images with their calibration, proprioception of the video frames and of the
robot). No simulator state, no Plus code. Every function returns a result with a `why` / `ok` field instead of
raising; the callers (runner, field) degrade along a fallback ladder.

Scene (measured on the three released Plus demonstrations, work/ana/): five flat target disks and four standing
boards alternate on one straight row (slots 0..8; targets on even slots, boards on odd slots). The execution layout
is the video layout scaled, rotated and shifted (and the boards are taller); boards keep their colours within one
episode, so slot k of the video is slot k of the execution once both rows are oriented by their board colours.

Route: the conditioning video moves the stick tip from target to neighbouring target ("hops"), passing the board
between them on one side. The evaluator's side rule in the original RoboMME (and the Plus subgoal wording) is the sign
of the mean cross product  (B - A) x (tip - A)  over the tip trace of a hop A -> B: positive = "clockwise" = the arc
lies to the LEFT of the travel direction. A Plus "move" of several targets is a run of hops with one direction.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from perception import backproject

BOARD_MIN_Z = 0.035      # m; points above this (and below STICK_CUT) belong to boards (targets are flat disks)
STICK_CUT = 0.30         # m; points above this are the robot (stick, hand) at the home pose
DISK_MAX_Z = 0.035       # m; target disk points lie below this
VISIT_XY = 0.03          # m; video tip within this xy distance of a target: a visit
LOW_DZ = 0.06            # m; a video visit needs the tip within this height of its lowest height in the video


# ----------------------------------------------------------------------------------------------- views
def view_points(depth_mm, extrinsic, K):
    """World points (H, W, 3) of one RGB-D view; NaN where the depth is missing."""
    d = np.asarray(depth_mm, dtype=float).squeeze()
    if np.nanmax(d) < 20.0:
        d = d * 1000.0
    W = backproject(d, np.asarray(extrinsic, dtype=float), np.asarray(K, dtype=float))
    W[~(d > 1.0)] = np.nan
    return W


def _hsv(rgb):
    a = np.asarray(rgb, dtype=float) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return mx, sat


def stick_offset(depth_mm, extrinsic, K, eef):
    """Height of the stick's lowest point above the robot's TCP (eef_state) from a wrist depth image taken with the
    stick hanging over a distant table (home pose). 0 for the standard stick (tip = TCP); 0.05-0.07 for the short
    sticks of the Plus medium / hard demonstrations. Returns (offset_m or None, info)."""
    try:
        W = view_points(depth_mm, extrinsic, K)
        eef = np.asarray(eef, dtype=float)[:3]
        rel = W.reshape(-1, 3) - eef
        cam_d = np.asarray(depth_mm, dtype=float).squeeze().reshape(-1)
        if np.nanmax(cam_d) < 20.0:
            cam_d = cam_d * 1000.0
        near = np.isfinite(rel[:, 2]) & (cam_d > 1.0) & (cam_d < 300.0) & (np.linalg.norm(rel[:, :2], axis=1) < 0.03)
        if near.sum() < 30:
            return None, {"why": f"{int(near.sum())} stick pixels", "n": int(near.sum())}
        z = rel[near, 2]
        off = float(np.percentile(z, 1))
        if eef[2] - (W.reshape(-1, 3)[near, 2].min()) < -0.4:
            return None, {"why": "stick below the table?"}
        return max(0.0, off), {"n": int(near.sum()), "zmin": round(float(z.min()), 4), "p1": round(off, 4)}
    except Exception as exc:          # noqa: BLE001
        return None, {"why": repr(exc)}


# ----------------------------------------------------------------------------------------------- layout
def detect_layout(rgb, depth_mm, extrinsic, K, view="wrist", exclude=None):
    """Targets and boards of one view (`exclude`: optional function of world points (N, 3) -> bool, the robot body).

    Returns a dict: ok, why, targets (5 x 2, slot order), boards (list of 4 dicts: xy, half_u, half_n, top, rgb),
    u (row direction, unit), n (normal), spacing (target to target), origin (row centre), detections (raw)."""
    out = {"ok": False, "view": view}
    try:
        W = view_points(depth_mm, extrinsic, K)
        if exclude is not None:
            flat = W.reshape(-1, 3)
            fin = np.isfinite(flat[:, 2])
            m = np.zeros(len(flat), dtype=bool)
            m[fin] = exclude(flat[fin])
            W[m.reshape(W.shape[:2])] = np.nan
        rgb = np.asarray(rgb)
        z = W[..., 2]
        fin = np.isfinite(z)
        inside = fin & (np.abs(W[..., 0] + 0.1) < 0.45) & (np.abs(W[..., 1]) < 0.5)
        bmask = inside & (z > BOARD_MIN_Z) & (z < STICK_CUT)
        val, sat = _hsv(rgb)
        dmask = inside & (z < DISK_MAX_Z) & (z > -0.01) & (sat < 0.25) & (val > 0.55)
        boards = _boards(W, rgb, bmask)
        disks = _disks(W, dmask)
        out["detections"] = {"boards": [{"xy": b["xy"].round(4).tolist(), "top": round(b["top"], 4), "rgb": b["rgb"],
                                         "npx": b["npx"]} for b in boards],
                             "disks": [d.round(4).tolist() for d in disks]}
        row = fit_row(boards, disks)
        out.update(row)
        out["view"] = view
        return out
    except Exception as exc:          # noqa: BLE001
        out["why"] = f"layout error {exc!r}"
        return out


def _boards(W, rgb, mask):
    lab, n = ndimage.label(mask)
    res = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 25:
            continue
        P = W[m]
        top = float(np.nanpercentile(P[:, 2], 97))
        tm = P[:, 2] > top - 0.012
        if tm.sum() < 6:
            continue
        xy = P[tm, :2].mean(0)
        col = np.median(rgb[m][tm], axis=0)
        res.append({"xy": xy, "top": top, "rgb": [int(c) for c in col], "pts": P[tm, :2], "npx": int(m.sum())})
    # merge components of one board split by an occlusion edge (closer than 4 cm, similar colour)
    merged = []
    for b in sorted(res, key=lambda b: -b["npx"]):
        for m in merged:
            if np.linalg.norm(m["xy"] - b["xy"]) < 0.04 and np.abs(np.array(m["rgb"]) - b["rgb"]).max() < 40:
                m["pts"] = np.vstack([m["pts"], b["pts"]])
                m["xy"] = m["pts"].mean(0)
                m["top"] = max(m["top"], b["top"])
                m["npx"] += b["npx"]
                break
        else:
            merged.append(dict(b))
    for b in merged:
        b["xy"] = np.asarray(b["xy"], dtype=float)
    return merged


def _disks(W, mask):
    lab, n = ndimage.label(mask)
    res = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 4:
            continue
        P = W[m][:, :2]
        ext = np.ptp(P, axis=0).max()
        if ext > 0.07:             # a long white streak (the drawn trail), not a disk
            continue
        res.append(P.mean(0))
    # merge pieces of one disk (rings split by the colour mask)
    merged = []
    for d in res:
        for k, m in enumerate(merged):
            if np.linalg.norm(m - d) < 0.025:
                merged[k] = (m + d) / 2
                break
        else:
            merged.append(d)
    return merged


def fit_row(boards, disks):
    """Row fit with an outlier rescue: when all boards do not fit one row, each board in turn is left out (a robot
    part or a stray object taken for a board) and the best fit of the rest is used."""
    out = _fit_row(boards, disks)
    if out.get("ok") or len(boards) < 3:
        return out
    best = None
    for i in range(len(boards)):
        r = _fit_row(boards[:i] + boards[i + 1:], disks)
        if r.get("ok") and (best is None or (r["n_boards"], -r["fit_rms"]) > (best["n_boards"], -best["fit_rms"])):
            best = r
    if best is not None:
        best["why"] = "one board candidate left out"
        return best
    return out


def _fit_row(boards, disks):
    """Fit the 9-slot row to the detected boards (odd slots) and disks (even slots).

    The row line comes from the boards (tall, always well detected); disks count only near that line and away from
    the boards (a bright board top or the robot base is not a target). Slot spacing and origin are a least-squares
    fit of every object's position along the row to its slot (boards odd, disks even)."""
    out = {"ok": False}
    B = [b for b in boards if 0.06 < b["top"] < 0.22]
    if len(B) < 2:
        out["why"] = f"{len(B)} boards detected"
        return out
    PB = np.array([b["xy"] for b in B])
    c0 = PB.mean(0)
    _, _, vt = np.linalg.svd(PB - c0)
    u = vt[0] / np.linalg.norm(vt[0])
    nrm = np.array([-u[1], u[0]])
    D = []
    for d in disks:
        d = np.asarray(d, dtype=float)
        if abs((d - c0) @ nrm) < 0.03 and min(np.linalg.norm(PB - d, axis=1)) > 0.035:
            D.append(d)
    if D:
        P = np.vstack([PB, np.array(D)])
        c0 = P.mean(0)
        _, _, vt = np.linalg.svd(P - c0)
        u2 = vt[0] / np.linalg.norm(vt[0])
        if abs(u2 @ u) > 0.97:
            u = u2 if u2 @ u > 0 else -u2
    if u[1] < 0:
        u = -u
    nrm = np.array([-u[1], u[0]])
    tb = np.array(sorted((b - c0) @ u for b in PB))
    td = np.array(sorted((d - c0) @ u for d in D))
    gaps = np.diff(tb)
    base = float(np.min(gaps[gaps > 0.06])) if np.any(gaps > 0.06) else 0.15
    sp = float(np.median(gaps / np.maximum(1, np.round(gaps / base)))) if len(gaps) else 0.15
    best = None
    for _ in range(2):
        for k0 in range(4):                          # the first detected board is board k0 (slot 2 k0 + 1)
            sb = [2 * (k0 + int(round((t - tb[0]) / sp))) + 1 for t in tb]
            if max(sb) > 7:
                continue
            o0 = float(np.mean([t - (q - 4) * sp / 2 for t, q in zip(tb, sb)]))
            sd = []
            for t in td:
                q = (t - o0) / (sp / 2) + 4
                qi = int(round(q / 2) * 2)
                sd.append(qi if 0 <= qi <= 8 and abs(q - qi) < 0.5 else None)
            ts = np.array(list(tb) + [t for t, q in zip(td, sd) if q is not None])
            qs = np.array(sb + [q for q in sd if q is not None], dtype=float)
            A = np.stack([np.ones_like(qs), (qs - 4) / 2], 1)
            (o, spf), *_ = np.linalg.lstsq(A, ts, rcond=None)
            res = ts - A @ np.array([o, spf])
            outside = sum(1 for t in td if not (-0.6 < (t - o) / spf * 2 + 4 < 8.6))
            score = float(np.sqrt(np.mean(res ** 2))) + 0.02 * outside + 0.005 * sum(q is None for q in sd)
            if best is None or score < best[0]:
                best = (score, k0, float(o), float(spf))
        if best is None:
            break
        sp = best[3]
    if best is None or not (0.08 < best[3] < 0.25):
        out["why"] = f"board gaps {np.round(gaps, 3).tolist()} do not fit a row"
        return out
    _, k0, origin, sp = best
    lat = float(np.median([(b - c0) @ nrm for b in PB]))
    centre = c0 + origin * u + lat * nrm
    slot_xy = np.array([centre + (q - 4) * sp / 2 * u for q in range(9)])
    targets = slot_xy[0::2].copy()
    refined = []
    for k in range(5):
        near = [d for d in D if np.linalg.norm(d - targets[k]) < 0.2 * sp]
        if near:
            targets[k] = near[int(np.argmin([np.linalg.norm(d - targets[k]) for d in near]))]
            refined.append(k)
    boards_out = []
    for q in (1, 3, 5, 7):
        cand = [b for b in B if np.linalg.norm(b["xy"] - slot_xy[q]) < 0.3 * sp]
        if cand:
            b = min(cand, key=lambda b: np.linalg.norm(b["xy"] - slot_xy[q]))
            rel = b["pts"] - b["xy"]
            hu = float(np.percentile(np.abs(rel @ u), 95)) if len(rel) > 4 else 0.015
            hn = float(np.percentile(np.abs(rel @ nrm), 95)) if len(rel) > 4 else 0.03
            boards_out.append({"slot": q, "xy": np.asarray(b["xy"]).round(4).tolist(), "half_u": round(max(hu, 0.01), 4),
                               "half_n": round(max(hn, 0.02), 4), "top": round(b["top"], 4), "rgb": b["rgb"],
                               "seen": True})
        else:
            boards_out.append({"slot": q, "xy": slot_xy[q].round(4).tolist(), "half_u": 0.02, "half_n": 0.035,
                               "top": round(float(np.median([b["top"] for b in B])), 4), "rgb": None, "seen": False})
    out.update(ok=True, why="", u=u.round(5).tolist(), n=nrm.round(5).tolist(), spacing=round(sp, 4),
               centre=centre.round(4).tolist(), targets=targets.round(4).tolist(), refined=refined,
               boards=boards_out, n_boards=len(B), n_disks=len(D), fit_rms=round(best[0], 4))
    return out


def colour_order_matches(lay_a, lay_b):
    """+1 if the board colours of two layouts run in the same slot order, -1 if reversed, 0 if undecided."""
    try:
        ca = [b["rgb"] for b in lay_a["boards"]]
        cb = [b["rgb"] for b in lay_b["boards"]]

        def cost(seq):
            d = [np.abs(np.array(a, float) - np.array(b, float)).mean() for a, b in zip(ca, seq)
                 if a is not None and b is not None]
            return float(np.mean(d)) if d else None
        f, r = cost(cb), cost(cb[::-1])
        if f is None or r is None:
            return 0, {"forward": f, "reverse": r}
        if f + 8 < r:
            return 1, {"forward": round(f, 1), "reverse": round(r, 1)}
        if r + 8 < f:
            return -1, {"forward": round(f, 1), "reverse": round(r, 1)}
        return 0, {"forward": round(f, 1), "reverse": round(r, 1)}
    except Exception as exc:          # noqa: BLE001
        return 0, {"why": repr(exc)}


def flip_layout(lay):
    """The same layout with the slot order reversed (u -> -u)."""
    out = dict(lay)
    out["u"] = (-np.asarray(lay["u"])).tolist()
    out["n"] = (-np.asarray(lay["n"])).tolist()
    out["targets"] = lay["targets"][::-1]
    out["boards"] = [dict(b, slot=8 - b["slot"]) for b in lay["boards"][::-1]]
    out["refined"] = [4 - k for k in lay.get("refined", [])]
    return out


# ----------------------------------------------------------------------------------------------- route
def video_route(eef, targets, tip_offset=0.0):
    """Decode the hops of the conditioning video from the stick-tip trace and the video targets.

    Args:
        eef: (N, >=3) TCP positions of the video frames (time order).
        targets: (5, 2) video target positions, slot order.
        tip_offset: height of the video stick's tip above the TCP.

    Returns a dict: ok, why, start (target index), hops [{a, b, dir ('clockwise'|'counterclockwise'), cross,
    margin, frames}], visits [(frame, target)], confidence notes."""
    out = {"ok": False, "hops": [], "visits": []}
    try:
        E = np.asarray(eef, dtype=float)
        T = np.asarray(targets, dtype=float)
        ok = np.all(np.isfinite(E[:, :3]), axis=1)
        if ok.sum() < 10:
            out["why"] = "no TCP in the video frames"
            return out
        idx = np.nonzero(ok)[0]
        P = E[idx, :3].copy()
        P[:, 2] += tip_offset
        zlow = float(np.percentile(P[:, 2], 5))
        low = P[:, 2] < zlow + LOW_DZ
        d = np.linalg.norm(P[:, None, :2] - T[None], axis=2)
        near = d.argmin(1)
        dmin = d.min(1)
        visit = np.where(low & (dmin < VISIT_XY), near, -1)
        seq = []                     # [target, first frame index (into idx), last frame index]
        for i, v in enumerate(visit):
            if v < 0:
                continue
            if seq and seq[-1][0] == v:
                seq[-1][2] = i
            else:
                seq.append([int(v), i, i])
        out["visits"] = [(int(idx[a]), t) for t, a, _ in seq]
        if not seq:
            out["why"] = "the tip never came near a target"
            return out
        out["start"] = seq[0][0]
        hops, notes = [], []
        for (a, fa, la), (b, fb, lb) in zip(seq[:-1], seq[1:]):
            step = 1 if b > a else -1
            chain = list(range(a, b, step)) + [b]
            if len(chain) > 2:
                notes.append(f"visit {a}->{b} skips {len(chain) - 2} targets: split into hops")
            seg = P[la:fb + 1, :2]          # trace from leaving A to reaching B
            for x, y in zip(chain[:-1], chain[1:]):
                A, Bp = T[x], T[y]
                l = Bp - A
                rel = (P[fa:fb + 1, :2] if len(chain) == 2 else seg) - A
                cr = l[0] * rel[:, 1] - l[1] * rel[:, 0]
                mean = float(cr.mean()) if len(cr) else 0.0
                lat = (cr / max(np.linalg.norm(l), 1e-6))
                margin = float(np.max(np.abs(lat))) if len(lat) else 0.0
                hops.append({"a": int(x), "b": int(y), "dir": "clockwise" if mean > 0 else "counterclockwise",
                             "cross": round(mean, 5), "max_lateral": round(margin, 4),
                             "frames": [int(idx[la]), int(idx[fb])], "split": len(chain) > 2})
        # tail: the video may end before the tip settles on the last target (cut or sampled video); a trace that
        # leaves the last visited target, passes a board with a clear side and ends near the neighbouring target
        # is a last hop
        a, fa, la = seq[-1]
        tail = P[la:, :2]
        if len(tail) >= 8:
            end = tail[-1]
            dd = np.linalg.norm(T - end, axis=1)
            b = int(dd.argmin())
            if abs(b - a) == 1 and dd[b] < 0.06 and np.linalg.norm(end - T[a]) > 0.08 and P[-1, 2] < zlow + LOW_DZ + 0.03:
                l = T[b] - T[a]
                rel = tail - T[a]
                cr = l[0] * rel[:, 1] - l[1] * rel[:, 0]
                lat = cr / max(np.linalg.norm(l), 1e-6)
                if np.max(np.abs(lat)) > 0.04:
                    mean = float(cr.mean())
                    hops.append({"a": int(a), "b": b, "dir": "clockwise" if mean > 0 else "counterclockwise",
                                 "cross": round(mean, 5), "max_lateral": round(float(np.max(np.abs(lat))), 4),
                                 "frames": [int(idx[la]), int(idx[-1])], "split": False, "tail": True})
                    notes.append(f"last hop T{a}->T{b} inferred from the trace tail (video ends {dd[b]:.3f} m short)")
        out["hops"] = hops
        weak = [k for k, h in enumerate(hops) if h["max_lateral"] < 0.03 or abs(h["cross"]) < 1e-4]
        if weak:
            notes.append(f"hops {weak} have a small side margin")
        out["notes"] = notes
        out["ok"] = bool(hops) and not weak
        out["why"] = "" if out["ok"] else ("no hop" if not hops else "weak side margins")
        return out
    except Exception as exc:          # noqa: BLE001
        out["why"] = f"route error {exc!r}"
        return out


def moves_text(start, hops):
    """Human-readable route: start target and one line per hop, grouped into moves of one direction."""
    lines = [f"start T{start}"]
    for k, h in enumerate(hops):
        side = "left" if h["b"] > h["a"] else "right"
        lines.append(f"hop {k + 1}: T{h['a']} -> T{h['b']} ({h['dir']})")
    return "\n".join(lines)
