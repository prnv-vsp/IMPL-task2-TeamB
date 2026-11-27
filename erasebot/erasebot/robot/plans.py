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


class SmoothPath:
    """A polyline driven WITHOUT stopping at its corners and WITHOUT a jump in the velocity (for the robot's own
    Cartesian pose controller, which rejects a velocity jump as a reflex).

    Geometry: every corner is replaced by a tangent circular arc that passes at most `max_cut` from the corner point
    (its tangent points sit at most 0.4 x the adjacent segment length from the corner, so neighbouring arcs never
    overlap). The path is then tangent-continuous: the velocity direction turns smoothly. A 90 deg corner with
    max_cut = 0.8 mm gets a ~1.9 mm radius; the gentle corners of a finely sampled curve keep the curve's radius.
    Reversals (turn > ~179 deg) get no arc: the path slows down to a stop exactly at that point.

    Speed: v <= v_max on lines, v <= sqrt(a_lat * R) on an arc (sideways acceleration <= a_lat), 0 at the start, the
    end and a reversal. A forward and a backward pass limit the change of speed to a_tan; each cell (<= ds long) then
    runs with constant acceleration, so the speed is continuous and the acceleration changes by at most
    ~a_lat + 2 a_tan from one 1 ms tick to the next (~1500 m/s^3; Franka allows 6500 m/s^3).
    """

    def __init__(self, pts, v_max, max_cut=0.0008, a_lat=0.5, a_tan=0.5, ds=0.0002):
        Q = []
        for p in np.asarray(pts, float).reshape(-1, 3):        # drop repeated points
            if not Q or np.linalg.norm(p - Q[-1]) > 1e-7:
                Q.append(p)
        P = np.array(Q)
        seg = [float(np.linalg.norm(P[i + 1] - P[i])) for i in range(len(P) - 1)]
        # elements: ("line", A, d, length) | ("arc", A, d1, n, R, length) | ("stop", point, 0.0)
        elems, vlim, cur = [], [], P[0]
        for i in range(1, len(P) - 1):
            V = P[i]
            d1, d2 = (P[i] - P[i - 1]) / seg[i - 1], (P[i + 1] - P[i]) / seg[i]
            th = float(np.arccos(np.clip(d1 @ d2, -1.0, 1.0)))         # turn angle
            if th < 1e-6:
                continue                                                # straight on: no corner
            if th > np.pi - 2e-2:                                       # reversal: stop at the point
                self._line(elems, vlim, cur, V, v_max)
                elems.append(("stop", V.copy(), 0.0))
                vlim.append(0.0)
                cur = V
                continue
            R_cut = max_cut / (1.0 / np.cos(th / 2) - 1.0)               # arc radius that cuts max_cut
            L = min(R_cut * np.tan(th / 2), 0.4 * seg[i - 1], 0.4 * seg[i])
            R = L / np.tan(th / 2)
            A = V - d1 * L
            n = d2 - (d2 @ d1) * d1
            n /= np.linalg.norm(n)
            self._line(elems, vlim, cur, A, v_max)
            elems.append(("arc", A, d1, n, R, R * th))
            vlim.append(min(v_max, float(np.sqrt(a_lat * R))))
            cur = V + d2 * L
        self._line(elems, vlim, cur, P[-1], v_max)
        if not elems:                                           # a single point
            elems, vlim = [("stop", P[0].copy(), 0.0)], [0.0]
        self.elems = elems
        # s grid: the element boundaries + >= 2 cells per element, each <= ds; a speed limit per node
        s_nodes, lim, s_elem = [0.0], [0.0], []
        s_cur = 0.0
        for e, vl in zip(elems, vlim):
            s_elem.append(s_cur)
            length = e[-1]
            if length <= 0:                                     # a stop point: speed 0 here
                lim[-1] = 0.0
                continue
            k = max(2, int(np.ceil(length / ds)))
            lim[-1] = min(lim[-1], vl)
            for j in range(1, k + 1):
                s_nodes.append(s_cur + length * j / k)
                lim.append(vl)
            s_cur += length
        lim[-1] = 0.0
        self.s_elem = np.array(s_elem)
        s, v = np.array(s_nodes), np.array(lim)
        h = np.diff(s)
        for k in range(len(h)):                                 # forward: speed up at most a_tan
            v[k + 1] = min(v[k + 1], np.sqrt(v[k] ** 2 + 2 * a_tan * h[k]))
        for k in range(len(h) - 1, -1, -1):                     # backward: slow down at most a_tan
            v[k] = min(v[k], np.sqrt(v[k + 1] ** 2 + 2 * a_tan * h[k]))
        if len(h) == 0:                                         # nothing to drive
            s, v, h = np.array([0.0, 0.0]), np.zeros(2), np.array([0.0])
        self.s, self.v = s, v
        self.acc = np.where(h > 0, (v[1:] ** 2 - v[:-1] ** 2) / (2 * np.maximum(h, 1e-12)), 0.0)
        dt = np.where(h > 0, 2 * h / np.maximum(v[:-1] + v[1:], 1e-9), 0.0)
        self.T = np.concatenate([[0.0], np.cumsum(dt)])
        self.duration = float(self.T[-1])
        self.length = float(s[-1])

    @staticmethod
    def _line(elems, vlim, a, b, v_max):
        d = np.asarray(b, float) - a
        L = float(np.linalg.norm(d))
        if L > 1e-9:
            elems.append(("line", np.asarray(a, float).copy(), d / L, L))
            vlim.append(v_max)

    def s_at(self, t) -> float:
        t = min(max(t, 0.0), self.duration)
        k = min(max(int(np.searchsorted(self.T, t, side="right")) - 1, 0), len(self.s) - 2)
        tau = t - self.T[k]
        return float(min(self.s[k] + self.v[k] * tau + 0.5 * self.acc[k] * tau * tau, self.s[k + 1]))

    def point(self, s) -> np.ndarray:
        i = max(int(np.searchsorted(self.s_elem, s, side="right")) - 1, 0)
        e = self.elems[i]
        x = s - self.s_elem[i]
        if e[0] == "line":
            return e[1] + e[2] * min(max(x, 0.0), e[3])
        if e[0] == "arc":
            _, A, d1, n, R, length = e
            al = min(max(x, 0.0), length) / R
            return A + R * np.sin(al) * d1 + R * (1 - np.cos(al)) * n
        return e[1].copy()

    def at(self, t) -> np.ndarray:
        return self.point(self.s_at(t))


@dataclass
class _Move:
    pts: np.ndarray            # N x 3, base frame
    s: np.ndarray              # cumulative arc length, N
    duration: float
    f0: float
    f1: float
    stroke: int                # stroke index this move belongs to (-1: approach / leave)
    path: SmoothPath | None = None   # set: follow this (corner arcs + speed profile) instead of min-jerk along pts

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

    def smooth(self, pts, speed, f0=0.0, f1=0.0, stroke=-1, max_cut=0.0008, a_lat=0.5, a_tan=0.5):
        """A polyline without stops at its corners and without velocity jumps (SmoothPath); speed = cruise speed."""
        path = SmoothPath(pts, speed, max_cut, a_lat, a_tan)
        P = np.asarray(pts, float).reshape(-1, 3)
        self._t0.append(self.duration)
        self.moves.append(_Move(P, np.zeros(len(P)), max(path.duration, 1e-3), f0, f1, stroke, path))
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
        if m.path is not None:
            pos = m.path.at(t - self._t0[i])
        elif m.s[-1] > 0:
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
    stop_at_points: bool = False  # True: each stroke segment is its own move that stops at its end (DrawBot style)
    smooth: bool = False          # True: corners rounded (cut <= corner_cut) and a speed profile without velocity
                                  # jumps, `speed` = cruise speed (SmoothPath). For the robot's Cartesian pose
                                  # controller, which rejects the velocity jump at a sharp corner of a polyline.
    corner_cut: float = 0.0008    # m: how far a rounded corner may pass from the corner point (smooth)
    a_lat: float = 0.5            # m/s^2: sideways acceleration in a corner arc (smooth)
    a_tan: float = 0.5            # m/s^2: speeding up / slowing down along the path (smooth)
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
        if len(s.points) > 1 and ms.stop_at_points:
            for a, b in zip(s.points[:-1], s.points[1:]):
                plan.line(B(a, d), B(b, d), ms.speed, ms.push_n, ms.push_n, min_t=0.05, stroke=i)
        elif len(s.points) > 1 and ms.smooth:
            plan.smooth([B(p, d) for p in s.points], ms.speed, ms.push_n, ms.push_n, stroke=i,
                        max_cut=ms.corner_cut, a_lat=ms.a_lat, a_tan=ms.a_tan)
        elif len(s.points) > 1:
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
