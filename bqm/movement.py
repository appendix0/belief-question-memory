"""The robot's own movement, derived from the pose log when read (never stored): where it was, when it stood
still, turned, or went up or down. No model is called; the poses logged at every view are the evidence.

Segments, on the 1 Hz view log:
  still       moved less than STILL_SPEED m/s over a STILL_WINDOW s window, for at least STILL_MIN s
  turn        the heading (camera forward, on the ground plane) changed by more than TURN_DEG within TURN_WINDOW s;
              left or right, with the angle
  up / down   the height changed by more than CLIMB_M within CLIMB_WINDOW s (stairs, a ramp, an elevator)
"""
import json

import numpy as np

STILL_SPEED, STILL_WINDOW, STILL_MIN = 0.12, 4.0, 3.0
TURN_DEG, TURN_WINDOW = 45.0, 2.0
CLIMB_M, CLIMB_WINDOW = 0.5, 4.0


def _ts(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def track(mem, until, up=2):
    """(t, position, heading in degrees) per logged view up to `until`. up: the world axis that points up."""
    rows = mem.db.execute("SELECT t, pose FROM views WHERE t<=? ORDER BY t", (until,)).fetchall()
    if not rows:
        return np.zeros(0), np.zeros((0, 3)), np.zeros(0)
    t = np.array([r["t"] for r in rows], float)
    P = np.array([json.loads(r["pose"]) for r in rows], float)
    pos = P[:, :3, 3]
    ground = [a for a in range(3) if a != up]
    fwd = P[:, :3, 2]                                   # the camera looks along its z axis
    heading = np.degrees(np.arctan2(fwd[:, ground[1]], fwd[:, ground[0]]))
    return t, pos, heading


def _runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _back(t, i, window):
    """Index of the first view within `window` s before view i."""
    return int(np.searchsorted(t, t[i] - window - 1e-9))


def segments(mem, until, up=2):
    """Movement segments up to `until`, in time order: {"kind", "start", "end", ...}."""
    t, pos, head = track(mem, until, up)
    if len(t) < 2:
        return []
    out = []
    ground = [a for a in range(3) if a != up]
    speed = np.array([np.linalg.norm(pos[i, ground] - pos[j, ground]) / max(t[i] - t[j], 1e-9)
                      if (j := _back(t, i, STILL_WINDOW)) < i else np.inf for i in range(len(t))])
    still = []
    for a, b in _runs(speed < STILL_SPEED):
        start = t[_back(t, a, STILL_WINDOW)]             # the window that ended at view a began standing still
        if still and start <= still[-1]["end"]:           # touching or overlapping: one stretch of standing still
            still[-1]["end"] = float(t[b])
        else:
            still.append({"kind": "still", "start": float(start), "end": float(t[b])})
    out += [s for s in still if s["end"] - s["start"] >= STILL_MIN]
    turned = np.zeros(len(t))
    for i in range(len(t)):
        j = _back(t, i, TURN_WINDOW)
        turned[i] = (head[i] - head[j] + 180) % 360 - 180 if j < i else 0.0
    step = np.r_[0.0, (np.diff(head) + 180) % 360 - 180]   # heading change per view, wrapped to +-180
    for a, b in _runs(np.abs(turned) > TURN_DEG):
        j = _back(t, a, TURN_WINDOW)
        total = float(np.sum(step[j + 1:b + 1]))           # summed step by step: a 270 deg turn stays 270 deg
        out.append({"kind": "turn", "start": float(t[j]), "end": float(t[b]),
                    "side": "left" if total > 0 else "right", "deg": int(round(abs(total)))})
    climb = np.array([pos[i, up] - pos[j, up] if (j := _back(t, i, CLIMB_WINDOW)) < i else 0.0 for i in range(len(t))])
    for kind, mask in (("up", climb > CLIMB_M), ("down", climb < -CLIMB_M)):
        for a, b in _runs(mask):
            j = _back(t, a, CLIMB_WINDOW)
            out.append({"kind": kind, "start": float(t[j]), "end": float(t[b]),
                        "metres": round(float(pos[b, up] - pos[j, up]), 1)})
    return sorted(out, key=lambda s: s["start"])


def summary(mem, until, every_s=10.0, up=2):
    """The robot's path as text for the answerer: its position every `every_s` s, then its movement segments."""
    t, pos, _ = track(mem, until, up)
    if not len(t):
        return ""
    lines, nxt = [], t[0]
    for i in range(len(t)):
        if t[i] >= nxt or i == len(t) - 1:
            lines.append(f"{_ts(t[i])} at ({pos[i, 0]:.1f}, {pos[i, 1]:.1f}, {pos[i, 2]:.1f})")
            nxt = t[i] + every_s
    walked = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
    segs = []
    for s in segments(mem, until, up):
        span = f"{_ts(s['start'])}-{_ts(s['end'])}"
        segs.append({"still": f"{span} stood still",
                     "turn": f"{span} turned {s.get('side')} {s.get('deg')} deg",
                     "up": f"{span} went up {s.get('metres')} m",
                     "down": f"{span} went down {abs(s.get('metres') or 0)} m"}[s["kind"]])
    return (f"Walked {walked:.0f} m from {_ts(t[0])} to {_ts(t[-1])}.\nPositions: " + "; ".join(lines)
            + ("\nMovement: " + "; ".join(segs) if segs else ""))
