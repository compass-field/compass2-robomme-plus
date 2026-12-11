"""Evidence self-checks for the RoboMME-Plus meta skill (shared module, `plus-shared-v1`).

Every check returns `(ok, reasons)`: `ok` is True when the evidence passes, `reasons` lists what failed (empty when
ok). Checks never raise; malformed input fails the check with a reason instead. Combine them with `all_ok(...)`:

    ok, why = all_ok(
        count_plausible(len(objs), lo=1, hi=n_slots, what="objects"),
        colours_found(objs, needed=attributes_named_in_instruction),
        sizes_consistent([c.area for c in objs]),
        stable_counts(counts_last_10_frames),
        tracker_health(tracker.health()),
    )
    if not ok:
        evidence_uncertain(why)   # -> look-and-answer call (answer_sheet), never build on it

Objects may be plus_geo.GeoObject instances or dicts with the same keys (xy, area, top, colour{name} or colour).
"""
from __future__ import annotations

import numpy as np

COLOUR_ALIASES = {"grey": {"grey", "gray", "silver"}, "gray": {"grey", "gray", "silver"},
                  "purple": {"purple", "violet", "magenta"}, "magenta": {"magenta", "pink", "purple"},
                  "pink": {"pink", "magenta"}, "cyan": {"cyan", "teal", "turquoise", "blue"},
                  "orange": {"orange", "yellow", "red"}, "violet": {"violet", "purple"}}


def _get(o, key, default=None):
    if isinstance(o, dict):
        return o.get(key, default)
    return getattr(o, key, default)


def colour_of(o) -> str:
    c = _get(o, "colour")
    if isinstance(c, dict):
        c = c.get("name")
    return str(c or "unknown").lower()


def same_colour(a: str, b: str) -> bool:
    a, b = str(a).lower(), str(b).lower()
    return a == b or b in COLOUR_ALIASES.get(a, set()) or a in COLOUR_ALIASES.get(b, set())


def all_ok(*checks):
    """Combine check results: (all ok, all reasons)."""
    ok, why = True, []
    for c in checks:
        try:
            k, r = c
        except Exception:          # noqa: BLE001
            k, r = False, [f"malformed check result {c!r}"]
        ok = ok and bool(k)
        why += list(r or [])
    return ok, why


def count_plausible(n, lo=None, hi=None, expected=None, tol=0, what="objects"):
    """`n` within [lo, hi], and within `tol` of `expected` when given (e.g. no more hidden objects than
    things that can hide them; as many items as the instruction implies)."""
    try:
        n = int(n)
    except Exception:          # noqa: BLE001
        return False, [f"{what}: count {n!r} is not a number"]
    why = []
    if lo is not None and n < lo:
        why.append(f"{what}: {n} < minimum {lo}")
    if hi is not None and n > hi:
        why.append(f"{what}: {n} > maximum {hi}")
    if expected is not None and abs(n - int(expected)) > tol:
        why.append(f"{what}: {n} found, {expected} expected (tolerance {tol})")
    return not why, why


def colours_found(objs, needed, counts=None):
    """Every colour the instruction needs is present (and at least `counts[colour]` times when given)."""
    try:
        have = [colour_of(o) for o in objs or []]
        why = []
        for c in needed or []:
            k = sum(1 for h in have if same_colour(c, h))
            need = int((counts or {}).get(c, 1))
            if k < need:
                why.append(f"colour {c}: {k} found, {need} needed")
        return not why, why
    except Exception as exc:          # noqa: BLE001
        return False, [f"colours_found failed: {exc!r}"]


def sizes_consistent(values, rel_tol=0.6, ref=None, what="object sizes"):
    """All values within `rel_tol` (relative) of `ref` (default: their median). For footprint areas of objects that
    should be alike (look-alike objects); a merged or split detection stands out."""
    try:
        v = np.asarray([float(x) for x in values or []])
        if len(v) == 0:
            return True, []
        r = float(np.median(v)) if ref is None else float(ref)
        if r <= 0:
            return False, [f"{what}: reference {r} not positive"]
        bad = [i for i, x in enumerate(v) if abs(x - r) / r > rel_tol]
        if bad:
            return False, [f"{what}: items {bad} differ from {r:.4g} by more than {int(rel_tol * 100)}% "
                           f"({[round(float(v[i]), 5) for i in bad]})"]
        return True, []
    except Exception as exc:          # noqa: BLE001
        return False, [f"sizes_consistent failed: {exc!r}"]


def stable_counts(counts, max_spread=0, min_frames=3, what="count"):
    """Counts over neighbouring frames agree (max - min <= max_spread) and there are enough frames."""
    try:
        c = [int(x) for x in counts or []]
        if len(c) < min_frames:
            return False, [f"{what}: only {len(c)} frames (need {min_frames})"]
        if max(c) - min(c) > max_spread:
            return False, [f"{what} unstable over {len(c)} frames: {min(c)}..{max(c)}"]
        return True, []
    except Exception as exc:          # noqa: BLE001
        return False, [f"stable_counts failed: {exc!r}"]


def stable_positions(tracks, max_jump=0.03, what="positions"):
    """Positions of the same objects over neighbouring frames do not jump: `tracks` is {key: [xy, ...]}."""
    try:
        why = []
        for k, seq in (tracks or {}).items():
            P = np.asarray(seq, dtype=float).reshape(-1, 2)
            if len(P) >= 2:
                j = float(np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)))
                if j > max_jump:
                    why.append(f"{what}: {k} jumped {j:.3f} m between frames")
        return not why, why
    except Exception as exc:          # noqa: BLE001
        return False, [f"stable_positions failed: {exc!r}"]


def tracker_health(h, max_merges=0, max_unseen=30, keys=None, need_started=True):
    """Tracker health from a health dict: started, identity merges, tracks unseen for long. Accepts
    plus_geo.GeoTracker.health() or any tracker summary with the same keys (`n_merges`, tracks{miss}).
    `keys` limits the unseen check to the tracks that matter (the targets)."""
    try:
        h = h or {}
        why = []
        if need_started and not h.get("started", False):
            why.append("tracker not started")
        m = h.get("merges", h.get("n_merges", 0))
        m = len(m) if isinstance(m, (list, tuple)) else int(m or 0)
        if m > max_merges:
            why.append(f"tracker: {m} identity merge(s)")
        unseen = h.get("unseen")
        if unseen is None and isinstance(h.get("tracks"), dict):
            unseen = {k: v.get("miss", 0) for k, v in h["tracks"].items() if isinstance(v, dict)}
        for k, miss in (unseen or {}).items():
            if keys is not None and k not in keys and str(k) not in {str(x) for x in keys}:
                continue
            if int(miss) > max_unseen:
                why.append(f"tracker: {k} unseen for {miss} steps")
        return not why, why
    except Exception as exc:          # noqa: BLE001
        return False, [f"tracker_health failed: {exc!r}"]


def unambiguous(scores, margin=0.15, what="choice"):
    """The best of several hypothesis scores beats the second by at least `margin` (relative to the best)."""
    try:
        s = sorted((float(x) for x in (scores.values() if isinstance(scores, dict) else scores or [])), reverse=True)
        if not s:
            return False, [f"{what}: no hypotheses"]
        if len(s) == 1:
            return True, []
        if s[0] <= 0 or (s[0] - s[1]) / max(abs(s[0]), 1e-9) < margin:
            return False, [f"{what}: best {s[0]:.3g} and second {s[1]:.3g} within margin {margin}"]
        return True, []
    except Exception as exc:          # noqa: BLE001
        return False, [f"unambiguous failed: {exc!r}"]


def scene_ok(scene, expected=None, lo=1, hi=None, needed_colours=(), max_warnings=0):
    """Standard check of one plus_geo Scene: plane found, warnings, count range, colours, sizes."""
    try:
        objs = [o for o in scene.objects if _get(o, "kind", "object") == "object"]
        checks = [count_plausible(len(objs), lo=lo, hi=hi, expected=expected, what="objects"),
                  colours_found(objs, needed_colours),
                  sizes_consistent([_get(o, "area") for o in objs], rel_tol=1.0)]
        w = list(getattr(scene, "warnings", []) or [])
        if len(w) > max_warnings:
            checks.append((False, [f"perception warning: {x}" for x in w]))
        return all_ok(*checks)
    except Exception as exc:          # noqa: BLE001
        return False, [f"scene_ok failed: {exc!r}"]


class Evidence:
    """A value with its check result: `Evidence(value, *checks)`; `.ok`, `.reasons`, `.uncertain`."""

    def __init__(self, value, *checks):
        self.value = value
        self.ok, self.reasons = all_ok(*checks)

    @property
    def uncertain(self) -> bool:
        return not self.ok

    def __repr__(self):
        return f"Evidence(ok={self.ok}, reasons={self.reasons})"
