"""Turn a StrokeList (board mm) into a motion plan for Pranav's control loop.

The loop only needs `plan.duration` and `plan(t) -> (position, rotation, push force)`, so this is a drop-in for his
trajectory.Plan. The difference: a whole stroke (polyline) is one move with one minimum-jerk time profile along its
arc length, so the tool does not stop at every point (his Plan stops at each segment end and takes >= 0.5 s each).

Per stroke:  travel at lift height -> down to `approach` and settle -> creep to the surface (the move ENDS there,
             so the tool lands slowly) -> ramp the push up while sinking `depth` below the surface -> follow the
             stroke -> ramp the push down -> up to lift height.

Why `depth`: with the target exactly on the surface the soft spring lets the tool float 1-3 mm above the board while
it moves (sim: 4 % contact at 3 N). A target a few mm below the surface plus the push keeps it in contact
(sim: ~90 %). Landing at speed instead gave 20-30 N spikes, hence the creep that ends on the surface.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np

from ..board import BoardGeometry
from ..drawing.strokes import Stroke


def _min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _rotvec_to_R(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _rot_error(R_des, R):
    R_err = R_des @ R.T
    angle = np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]])
    return axis / (2 * np.sin(angle)) * angle


@dataclass
class _Move:
    pts: np.ndarray            # N x 3, base frame
    s: np.ndarray              # cumulative arc length, N
    duration: float
    f0: float
    f1: float
    stroke: int                # stroke index this move belongs to (-1: approach / leave)

    @property
    def end(self):
        return self.pts[-1]


@dataclass
class PathPlan:
    R_start: np.ndarray
    R_target: np.ndarray
    ramp_s: float = 1.5                          # orientation ramp from R_start to R_target at the start
    moves: list[_Move] = field(default_factory=list)
    _t0: list[float] = field(default_factory=list)

    def polyline(self, pts, speed, f0=0.0, f1=0.0, min_t=0.05, stroke=-1):
        P = np.asarray(pts, float).reshape(-1, 3)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        t = max(1.875 * s[-1] / speed, min_t)    # min-jerk peak speed = 1.875 x average
        self._t0.append(self.duration)
        self.moves.append(_Move(P, s, t, f0, f1, stroke))
        return self

    def line(self, a, b, speed, f0=0.0, f1=0.0, min_t=0.05, stroke=-1):
        return self.polyline([a, b], speed, f0, f1, min_t, stroke)

    def wait(self, p, seconds, f0=0.0, f1=0.0, stroke=-1):
        return self.polyline([p, p], 1.0, f0, f1, seconds, stroke)

    @property
    def duration(self) -> float:
        return self._t0[-1] + self.moves[-1].duration if self.moves else 0.0

    @property
    def end(self):
        return self.moves[-1].end

    def stroke_at(self, t) -> int:
        """Index of the stroke being worked on at time t (the last one started)."""
        i = max(bisect.bisect_right(self._t0, t) - 1, 0)
        while i >= 0 and self.moves[i].stroke < 0:
            i -= 1
        return self.moves[i].stroke if i >= 0 else -1

    def __call__(self, t):
        t = min(max(t, 0.0), self.duration)
        i = max(bisect.bisect_right(self._t0, t) - 1, 0)
        m = self.moves[i]
        a = _min_jerk(min((t - self._t0[i]) / m.duration, 1.0)) if m.duration > 0 else 1.0
        if m.s[-1] > 0:
            si = a * m.s[-1]
            pos = np.array([np.interp(si, m.s, m.pts[:, k]) for k in range(3)])
        else:
            pos = m.pts[0].copy()
        force = m.f0 + a * (m.f1 - m.f0)
        r = _min_jerk(min(t / self.ramp_s, 1.0)) if self.ramp_s > 0 else 1.0
        R = _rotvec_to_R(r * _rot_error(self.R_target, self.R_start)) @ self.R_start
        return pos, R, force


@dataclass
class MotionSettings:
    push_n: float                 # force while in contact
    speed: float                  # m/s in contact
    travel: float = 0.25          # m/s tool up
    lift: float = 0.012           # m above the board between strokes
    entry: float = 0.10           # m above the board when arriving / leaving
    vertical: float = 0.035       # m/s up and down above `approach`
    approach: float = 0.008       # m: settle here, then creep down...
    approach_speed: float = 0.010 # ...at this speed (m/s), ending on the surface
    settle_s: float = 0.25        # s to settle at `approach` before creeping
    depth: float = 0.005          # m: target below the surface while in contact (see above)
    press_s: float = 0.3          # s to ramp the push up and down, standing still
    min_move_s: float = 0.6       # s: short up/down and travel moves take at least this long
    hover: float = 0.0            # m: dry run, the whole path this high above the board, no contact, no push
    # Tuned in the sim on IMPL (3 N): 71 s instead of 87 s, peak 17 N, 91 % contact. Faster landing (15-20 mm/s,
    # shorter settling) saved a few more seconds but gave 21-32 N peaks and a safety stop.


def strokes_plan(geometry: BoardGeometry, board, strokes: list[Stroke], start_pos, R_start,
                 ms: MotionSettings) -> PathPlan:
    """board: Pranav's Board (to_base(u, v, h), tool_rotation). Stroke points are UI mm."""
    if not strokes:
        raise ValueError("No strokes to run.")

    def B(xy, h):
        u, v = geometry.to_drawing(*xy)
        return board.to_base(float(u), float(v), h + ms.hover)

    if ms.hover > 0:                                    # dry run: same path, lifted, nothing pressed
        ms = MotionSettings(**{**ms.__dict__, "push_n": 0.0, "depth": 0.0})
    plan = PathPlan(np.asarray(R_start, float), board.tool_rotation(np.asarray(R_start, float)))
    first = strokes[0].points[0]
    mt, d = ms.min_move_s, -ms.depth
    plan.line(start_pos, B(first, ms.entry), ms.travel, min_t=1.5)
    plan.line(B(first, ms.entry), B(first, ms.lift), ms.vertical, min_t=mt)
    prev = first
    for i, s in enumerate(strokes):
        p0 = s.points[0]
        if i:
            plan.line(B(prev, ms.lift), B(p0, ms.lift), ms.travel, min_t=mt, stroke=i)
        plan.line(B(p0, ms.lift), B(p0, ms.approach), ms.vertical, min_t=mt, stroke=i)
        plan.wait(B(p0, ms.approach), ms.settle_s, stroke=i)
        plan.line(B(p0, ms.approach), B(p0, 0.0), ms.approach_speed, stroke=i)       # lands slowly
        plan.line(B(p0, 0.0), B(p0, d), 1.0, 0.0, ms.push_n, min_t=ms.press_s, stroke=i)
        if len(s.points) > 1:
            plan.polyline([B(p, d) for p in s.points], ms.speed, ms.push_n, ms.push_n, stroke=i)
        last = s.points[-1]
        plan.line(B(last, d), B(last, 0.0), 1.0, ms.push_n, 0.0, min_t=ms.press_s, stroke=i)
        plan.line(B(last, 0.0), B(last, ms.lift), ms.vertical, min_t=mt, stroke=i)
        prev = last
    plan.line(B(prev, ms.lift), B(prev, ms.entry), ms.vertical, min_t=mt)
    return plan


def work_area_uv(geometry: BoardGeometry, strokes: list[Stroke], pad_m: float = 0.0):
    """(u_range, v_range) in metres covering every stroke point, grown by pad_m: for the loop's safety check."""
    pts = np.array([p for s in strokes for p in s.points], float)
    u, v = geometry.to_drawing(pts[:, 0], pts[:, 1])
    return (float(u.min() - pad_m), float(u.max() + pad_m)), (float(v.min() - pad_m), float(v.max() + pad_m))
