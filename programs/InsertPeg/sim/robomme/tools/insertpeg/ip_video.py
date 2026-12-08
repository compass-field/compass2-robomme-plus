"""InsertPeg Plus: demonstration evidence from the robot's own readings in the conditioning video (no model call).

The conditioning video shows the expert grasping one end of one peg, lifting it, turning it, carrying it to one side
of the box and pushing it into the hole along the hole axis. Every video frame carries the robot's TCP pose and finger
opening, so the evidence is read from them:

  grasp   the TCP pose (x, y, z, yaw) just before the fingers first close low over the table and stay closed on
          something (finger opening between LOST_MAX and OPEN_MIN ten frames later)
  lift    the highest TCP point of the carry (grasp .. re-opening or video end)
  push    the final low block of the carry: the TCP moves along a straight line at a nearly constant height; a line
          fit gives the push direction u (the hole axis, pointing into the box), its start (standoff) and end points,
          the push height, the hand yaw while pushing and the height of the approach above the standoff
  side    "left" when the push runs toward -y (the gripper comes from the larger-y side), else "right"

The execution scene is the video's start layout (the pegs are put back), so the grasp pose is also the target of the
execution, and the push line, corrected for any difference between the execution grasp and the video grasp, is where
the carried peg goes in. `evidence(frames)` never raises: missing or ambiguous readings give ok=False with reasons.
"""
from __future__ import annotations

import numpy as np

OPEN_MIN = 0.030      # one finger's opening (m) above which the gripper counts as open (open: 0.04)
LOST_MAX = 0.002      # below this the fingers closed on nothing
LOW_GRASP = 0.06      # TCP height (m) below which a closure is a grasp from the table
PUSH_BAND = 0.015     # push block: TCP within this height of the final push height
PUSH_MIN = 0.025      # shortest push (m) that counts


def _wrap(a):
    return (np.asarray(a, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def arrays(frames):
    """TCP poses (n, 6) and finger openings (n,) of the frames; NaN where a frame has no reading."""
    E = np.full((len(frames), 6), np.nan)
    F = np.full(len(frames), np.nan)
    for i, f in enumerate(frames):
        e = f.get("eef") if isinstance(f, dict) else None
        if e is not None and np.size(e) >= 6:
            E[i] = np.asarray(e, dtype=float).reshape(-1)[:6]
        g = f.get("finger") if isinstance(f, dict) else None
        if g is not None and np.isfinite(g):
            F[i] = float(g)
    return E, F


def evidence(frames) -> dict:
    """Read grasp, lift and push from the robot's readings in the video frames (see module doc)."""
    out = {"ok": False, "why": [], "n_frames": len(frames)}
    try:
        E, F = arrays(frames)
        okr = np.isfinite(E).all(1) & np.isfinite(F)
        out["readings"] = int(okr.sum())
        if okr.sum() < max(20, 0.3 * len(frames)):
            out["why"].append(f"robot readings in only {int(okr.sum())} of {len(frames)} frames")
            return out
        # fill gaps forward so that indices stay those of the frames
        for i in range(1, len(F)):
            if not okr[i]:
                E[i], F[i] = E[i - 1], F[i - 1]
        closed = F < OPEN_MIN
        tg = None
        for t in range(1, len(F)):
            if closed[t] and not closed[t - 1] and E[t, 2] < LOW_GRASP:
                k = min(len(F) - 1, t + 10)
                if LOST_MAX < F[k] < OPEN_MIN and closed[t:k + 1].all():
                    tg = t
                    break
        if tg is None:
            out["why"].append("no grasp: the fingers never closed low on something")
            return out
        g = E[tg - 1].copy()
        out["grasp"] = {"frame": int(tg), "p": g[:3].tolist(), "yaw": float(g[5]), "rpy": g[3:].tolist(),
                        "finger_held": float(np.median(F[tg + 5:min(len(F), tg + 25)]))}
        tr = next((t for t in range(tg + 1, len(F)) if F[t] > OPEN_MIN), len(F))
        out["release_frame"] = int(tr) if tr < len(F) else None
        C = E[tg:tr]
        if len(C) < 30:
            out["why"].append(f"carry too short ({len(C)} frames)")
            return out
        tl = int(np.argmax(C[:, 2]))
        out["lift"] = {"frame": int(tg + tl), "z": float(C[tl, 2]), "p": C[tl, :3].tolist(), "yaw": float(C[tl, 5])}
        post = C[tl:]
        # the final push height: median height of the last quarter of the low part of the carry
        zlow = float(np.min(post[:, 2]))
        low = np.where(post[:, 2] < zlow + 0.04)[0]
        if len(low) < 10:
            out["why"].append("no low part after the lift")
            return out
        tail = post[low[len(low) // 2]:]
        zp = float(np.median(tail[tail[:, 2] < zlow + 0.04][:, 2]))
        inb = np.abs(post[:, 2] - zp) < PUSH_BAND
        # contiguous block of in-band frames that ends at the last in-band frame
        last = int(np.where(inb)[0][-1])
        first = last
        while first > 0 and inb[first - 1]:
            first -= 1
        B = post[first:last + 1]
        # the push: from where the TCP starts to move horizontally after the descent; line fit over the block
        xy = B[:, :2]
        d = np.linalg.norm(xy - xy[-1], axis=1)
        L = float(d.max())
        if L < PUSH_MIN:
            out["why"].append(f"push too short ({L:.3f} m)")
            return out
        c = xy.mean(0)
        _, _, vt = np.linalg.svd(xy - c)
        u = vt[0] / np.linalg.norm(vt[0])
        if np.dot(xy[-1] - xy[0], u) < 0:
            u = -u
        s = (xy - c) @ u
        res = (xy - c) @ np.array([-u[1], u[0]])
        start = c + u * s.min()
        end = c + u * s.max()
        # approach height above the standoff: the TCP height just before the descent into the push block
        pre = post[:first]
        z_over = float(pre[-1, 2]) if len(pre) else zp + 0.1
        j = len(pre) - 1
        while j > 0 and pre[j - 1, 2] > pre[j, 2] - 1e-4 and pre[j - 1, 2] - zp < 0.2:
            j -= 1
        if len(pre):
            z_over = float(pre[j, 2])
        out["push"] = {"first_frame": int(tg + tl + first), "last_frame": int(tg + tl + last), "u": u.tolist(),
                       "start": start.tolist(), "end": end.tolist(), "length": float(s.max() - s.min()), "z": zp,
                       "yaw": float(np.median(B[:, 5])), "rpy": np.median(B[:, 3:], axis=0).tolist(),
                       "line_rms": float(np.sqrt(np.mean(res ** 2))), "z_over": max(z_over, zp + 0.06),
                       "steps": int(len(B)), "speed": float((s.max() - s.min()) / max(1, len(B) - 1))}
        out["turn"] = float(_wrap(out["push"]["yaw"] - out["grasp"]["yaw"]))
        out["side"] = "left" if u[1] < 0 else "right"
        if out["push"]["line_rms"] > 0.006:
            out["why"].append(f"push not straight (rms {out['push']['line_rms']:.4f} m)")
            return out
        out["ok"] = True
    except Exception as exc:          # noqa: BLE001 - evidence never raises
        out["why"].append(f"evidence error {exc!r}")
        out["ok"] = False
    return out


def summary(ev: dict) -> str:
    """One line for the log."""
    if not ev.get("ok"):
        return f"video evidence not usable: {'; '.join(ev.get('why', [])) or 'unknown'}"
    g, p = ev["grasp"], ev["push"]
    return (f"grasp frame {g['frame']} at ({g['p'][0]:+.3f},{g['p'][1]:+.3f},{g['p'][2]:.3f}) yaw {g['yaw']:+.2f}; "
            f"lift {ev['lift']['z']:.3f}; push frames {p['first_frame']}-{p['last_frame']} from "
            f"({p['start'][0]:+.3f},{p['start'][1]:+.3f}) to ({p['end'][0]:+.3f},{p['end'][1]:+.3f}) "
            f"u ({p['u'][0]:+.3f},{p['u'][1]:+.3f}) z {p['z']:.3f} yaw {p['yaw']:+.2f} (turn {ev['turn']:+.2f}) "
            f"rms {p['line_rms'] * 1000:.1f} mm over {p['z_over']:.3f}; side {ev['side']}")
