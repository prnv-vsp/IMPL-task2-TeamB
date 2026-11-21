"""Trajectory generation (no path planning needed: the board is obstacle-free).

A trajectory is a list of straight segments. Each is followed with a
minimum-jerk time profile so velocity/acceleration start and end at zero.
"""
from dataclasses import dataclass

import numpy as np

import config as C


@dataclass
class Segment:
    start: np.ndarray
    end: np.ndarray
    duration: float
    force_start: float   # desired contact force (N) at segment start
    force_end: float     # ... and at the end (ramped smoothly in between)


def _min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Trajectory:
    def __init__(self, segments):
        self.segments = segments
        self.t_ends = np.cumsum([seg.duration for seg in segments])
        self.duration = float(self.t_ends[-1])

    def sample(self, t):
        """-> (position (3,), downward contact force in N)."""
        t = min(max(t, 0.0), self.duration)
        i = int(np.searchsorted(self.t_ends, t))
        i = min(i, len(self.segments) - 1)
        seg = self.segments[i]
        t0 = self.t_ends[i] - seg.duration
        s = _min_jerk((t - t0) / seg.duration)
        pos = seg.start + s * (seg.end - seg.start)
        force = seg.force_start + s * (seg.force_end - seg.force_start)
        return pos, force


def _seg(a, b, speed, f0=0.0, f1=0.0, min_t=0.5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    # min-jerk peak speed is 1.875x average, so stretch time accordingly
    t = max(1.875 * np.linalg.norm(b - a) / speed, min_t)
    return Segment(a, b, t, f0, f1)


def zigzag_points(x_range, y_range, spacing):
    """Boustrophedon pattern covering the rectangle (stripes along y)."""
    xs = np.arange(x_range[0], x_range[1] + 1e-9, spacing)
    pts = []
    for k, x in enumerate(xs):
        ys = y_range if k % 2 == 0 else y_range[::-1]
        pts += [(x, ys[0]), (x, ys[1])]
    return pts


def wipe_trajectory(start_pos):
    """Start pose -> hover -> touch down -> zigzag wipe -> lift -> back."""
    z_surf = C.BOARD_TOP_Z
    z_hover = z_surf + C.HOVER_HEIGHT
    F = C.CONTACT_FORCE
    pts = zigzag_points(C.WIPE_X, C.WIPE_Y, C.STRIPE_SPACING)

    first = np.array([*pts[0], z_hover])
    pre = np.array([*pts[0], z_surf + C.APPROACH_HEIGHT])
    touch = np.array([*pts[0], z_surf])
    segs = [
        _seg(start_pos, first, C.TRAVEL_SPEED),
        _seg(first, pre, 0.05),                                  # down, fast
        _seg(pre, touch, C.APPROACH_SPEED),                      # touch, slow, no push
        _seg(touch, touch, 1.0, 0.0, F, min_t=C.PRESS_TIME),    # stand still, ramp push
    ]
    for a, b in zip(pts[:-1], pts[1:]):
        segs.append(_seg([*a, z_surf], [*b, z_surf], C.WIPE_SPEED, F, F))
    last = np.array([*pts[-1], z_surf])
    segs += [
        _seg(last, last, 1.0, F, 0.0, min_t=C.PRESS_TIME),                 # unload
        _seg(last, last + [0, 0, C.APPROACH_HEIGHT], C.APPROACH_SPEED),
        _seg(last + [0, 0, C.APPROACH_HEIGHT], last + [0, 0, C.HOVER_HEIGHT], 0.05),
        _seg(last + [0, 0, C.HOVER_HEIGHT], start_pos, C.TRAVEL_SPEED),
    ]
    return Trajectory(segs)
