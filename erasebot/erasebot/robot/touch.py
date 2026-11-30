"""Touch calibration of the tool tip on the board (port of Yash's tcp_calibration.py onto Pranav's control loop).

After the camera calibration, the tool (pen) touches 5 points: the centre and 4 points 25 % in from the corners.
For each:  move above it -> descend along the board normal at 2 mm/s -> stop at 3 N, or give up 15 mm below the
camera plane -> back up. Contact = where the final force rise (above 1 N, minus the in-air force) starts: a line
through the rise extrapolated to 0 N (Yash takes the 1 N point, which sits 1 N / stiffness too deep on a springy
pen holder).  A plane through the contacts gives the board as the tool really meets it: offset and
tilt against the camera plane. A tool-length error moves all contacts by the same amount, so drawing on the touched
plane with the nominal tool is right (Yash).

TouchPlan is a plan for the loop (duration + plan(t) -> pos, R, push) that reacts to the force: the runner calls
observe() every tick and the plan shortens a descent as soon as it has its contact.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np

from ..board import BoardGeometry
from .plans import _min_jerk, _rot_error, _rotvec_to_R

INSET = 0.25           # touch points: this fraction of the way from each corner to the centre
APPROACH = 0.030       # m above the camera plane where the slow descent starts
HOVER = 0.050          # m above the plane when moving between points
OVERTRAVEL = 0.015     # m: give up when the TOOL is this far below the camera plane without contact
LAG_ALLOWANCE = 0.050  # m the TARGET may go further down: with soft gains + joint friction the tool hangs 1-3 cm
                       # behind its target, so the spring needs the extra travel to build up the contact force
BASELINE = 0.005       # m: force samples over the first 5 mm of the descent give the in-air value
REACH = 0.78           # m from the robot base: touch points further away are pulled in towards the centre
                       # (the FR3 reaches ~0.855 m; at the edge it cannot push, and the loop's safety stops at 0.85)


def touch_targets(g: BoardGeometry) -> list[tuple[str, tuple[float, float]]]:
    """(name, (x, y) in UI mm): the centre, then 25 % in from markers 0 to 3."""
    c = np.array([g.width_mm / 2, g.height_mm / 2])
    out = [("centre", tuple(c))]
    for i, p in g.marker_centres_mm().items():
        out.append((f"near marker {i}", tuple(np.asarray(p) + INSET * (c - np.asarray(p)))))
    return out


@dataclass
class _Seg:
    a: np.ndarray
    b: np.ndarray
    duration: float
    kind: str              # "move", "descend"
    target: int = -1


@dataclass
class TouchResult:
    names: list
    contacts: list                    # base-frame contact points (m) or None per target
    heights_mm: list                  # contact height above the camera plane (mm) or None
    forces_max: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return sum(c is not None for c in self.contacts) >= 3


class TouchPlan:
    def __init__(self, geometry: BoardGeometry, board, start_pos, R_start, speed=0.002, travel=0.15,
                 f_contact=1.0, f_stop=3.0, near=0.03):
        """near: m/s average for the last move down (HOVER -> APPROACH) before each descent."""
        self.board, self.speed, self.f_contact, self.f_stop = board, speed, f_contact, f_stop
        self.R0 = np.asarray(R_start, float)
        self.R1 = board.tool_rotation(self.R0)
        self.n = board.normal
        def B(xy, h):
            u, v = geometry.to_drawing(*xy)
            return board.to_base(float(u), float(v), h)

        self.targets = []
        centre = np.array([geometry.width_mm / 2, geometry.height_mm / 2])
        for name, xy in touch_targets(geometry):
            xy = np.asarray(xy, float)
            if np.linalg.norm(B(xy, HOVER)) > REACH:              # out of reach: move it towards the centre
                lo, hi = 0.0, 1.0                                  # fraction of the way to the centre
                for _ in range(30):
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if np.linalg.norm(B(xy + mid * (centre - xy), HOVER)) <= REACH else (mid, hi)
                xy, name = xy + hi * (centre - xy), f"{name} (pulled in: reach)"
            self.targets.append((name, tuple(xy)))

        segs, pos = [], np.asarray(start_pos, float)

        def move(b, v, min_t=0.6):
            nonlocal pos
            b = np.asarray(b, float)
            segs.append(_Seg(pos, b, max(1.875 * np.linalg.norm(b - pos) / v, min_t), "move"))
            pos = b

        first = self.targets[0][1]
        move(B(first, 0.10), travel, 1.5)
        for k, (_, xy) in enumerate(self.targets):
            move(B(xy, HOVER), travel)
            move(B(xy, APPROACH), near)
            end = B(xy, -(OVERTRAVEL + LAG_ALLOWANCE))
            segs.append(_Seg(pos, end, (APPROACH + OVERTRAVEL + LAG_ALLOWANCE) / speed, "descend", k))
            pos = end
            move(B(xy, HOVER), 0.03)                          # replaced by a retract from the stop point
        move(B(self.targets[-1][1], 0.10), 0.05)
        self.segs = segs
        self._retime()
        self.duration = self._t0[-1] + segs[-1].duration      # upper bound: every descent to the end
        self.done_at = None
        self._log: dict[int, list] = {}
        self.contacts: list = [None] * len(self.targets)
        self.fmax = [0.0] * len(self.targets)
        self._finished: set[int] = set()
        self._air: dict[int, list] = {}
        self._base: dict[int, float] = {}
        self._move_base: dict[int, float] = {}

    def _retime(self, from_index=0, start=None):
        if from_index == 0:
            self._t0 = list(np.cumsum([0.0] + [s.duration for s in self.segs[:-1]]))
            return
        t = start
        for j in range(from_index, len(self.segs)):
            self._t0[j] = t
            t += self.segs[j].duration

    def _index(self, t):
        return max(bisect.bisect_right(self._t0, t) - 1, 0)

    def __call__(self, t):
        i = self._index(t)
        s = self.segs[i]
        x = min(max((t - self._t0[i]) / s.duration, 0.0), 1.0) if s.duration > 0 else 1.0
        a = x if s.kind == "descend" else _min_jerk(x)              # descents at constant speed
        r = _min_jerk(min(t / 1.5, 1.0))
        R = _rotvec_to_R(r * _rot_error(self.R1, self.R0)) @ self.R0
        return s.a + a * (s.b - s.a), R, 0.0

    def current_target(self, t) -> int:
        s = self.segs[self._index(t)]
        return s.target if s.kind == "descend" else -1

    def observe(self, t, ee_pos, f_normal):
        """Every tick: log the descent; on f_stop (or the end of the descent) replace the rest by a retract.
        Cheap per tick: the in-air force is the median over the first BASELINE of travel, fixed after that."""
        i = self._index(t)
        s = self.segs[i]
        if i == len(self.segs) - 1 and t >= self._t0[i] + s.duration:
            self.done_at = self.done_at or t
        if s.kind != "descend" or i in self._finished:
            return
        k = s.target
        log = self._log.setdefault(k, [])
        travel = float((s.a - ee_pos) @ self.n)                       # how far the tool went down
        log.append((travel, float(f_normal), np.asarray(ee_pos, float).copy()))
        self.fmax[k] = max(self.fmax[k], float(f_normal))
        if k not in self._base:
            air = self._air.setdefault(k, [])
            if travel < BASELINE:
                air.append(float(f_normal))
                base = float(np.median(air))
            else:
                self._base[k] = base = float(np.median(air)) if air else float(f_normal)
        else:
            base = self._base[k]
        below = self.board.height(ee_pos) < -OVERTRAVEL           # the tool itself went past: no board there
        if f_normal - base > self.f_stop or below or t - self._t0[i] >= s.duration:
            self._finish(i, t, base)

    def _finish(self, i, t, base):
        """Contact = where the final force rise starts: a line through the rise (from f_contact up) extrapolated to
        0 N, so a springy contact (pen holder) does not bias it by f_contact / stiffness."""
        self._finished.add(i)
        k = self.segs[i].target
        log = self._log.get(k, [])
        F = np.array([f - base for _, f, _ in log])
        S = np.array([d for d, _, _ in log])
        P = np.array([p for _, _, p in log]) if log else np.zeros((0, 3))
        if len(F) and F[-1] > self.f_contact:
            below = np.nonzero(F <= self.f_contact)[0]
            j = below[-1] + 1 if len(below) else 0                  # first sample of the final rise
            rise = slice(max(j - 1, 0), len(F))
            s_c = None
            if len(F[rise]) >= 3 and np.ptp(S[rise]) > 1e-5:
                a, b = np.polyfit(S[rise], F[rise], 1)              # F = a * s + b  ->  0 N at s = -b / a
                if a > 0:
                    s_c = float(np.clip(-b / a, S[0], S[j]))
            if s_c is None:                                          # too few samples: interpolate at f_contact
                if j > 0 and F[j] != F[j - 1]:
                    w = (self.f_contact - F[j - 1]) / (F[j] - F[j - 1])
                    s_c = float(S[j - 1] + w * (S[j] - S[j - 1]))
                else:
                    s_c = float(S[j])
            order = np.argsort(S)
            self.contacts[k] = np.array([np.interp(s_c, S[order], P[order, c]) for c in range(3)])
        # stop the descent here: hold this point, then the retract (next segment) starts from it
        x, _, _ = self(t)
        s = self.segs[i]
        s.b, s.duration = x, max(t - self._t0[i], 1e-3)
        self.segs[i + 1].a = x
        self._retime(i + 1, self._t0[i] + s.duration)

    def excess_force(self, t, f_normal):
        """Force above the in-air value of the descent going on at plan time t, or None outside a descent / before
        its in-air value is known. For a safety stop that the arm's force ESTIMATE cannot trip in the air (it is
        off by several N while the arm moves fast or turns with an unmodelled tool)."""
        i = self._index(t)
        s = self.segs[i]
        if s.kind != "descend" or s.target not in self._base:
            return None
        return float(f_normal) - self._base[s.target]

    def safety(self, t, f_normal, descent_limit, move_limit):
        """Reason to stop now, or None. In a descent: the force above its in-air value > descent_limit (the plan
        itself stops at f_stop). In the slow move down to where a descent starts (below HOVER): the force above
        its value at the start of that move > move_limit: the tool hit something, e.g. the board because the tool is
        longer than set. The fast moves between the points are not checked: the arm's force estimate is off by
        several N while it moves fast or turns (the robot's own collision detection still watches them)."""
        i = self._index(t)
        s = self.segs[i]
        if s.kind == "descend":
            e = self.excess_force(t, f_normal)
            if e is not None and e > descent_limit:
                return f"{e:.1f} N above the in-air value while touching {self.targets[s.target][0]} " \
                       f"(> {descent_limit:g} N)"
            return None
        if not (self.board.height(s.b) < HOVER - 0.001 and self.board.height(s.b) < self.board.height(s.a)):
            return None                                   # not the slow move down above a point
        base = self._move_base.setdefault(i, float(f_normal))
        if f_normal - base > move_limit:
            return (f"the force rose {f_normal - base:.1f} N during a move in the air (> {move_limit:g} N): the tool "
                    "hit something. Eraser / pen longer than set (tool length)? Or the board higher than the camera "
                    "calibration says?")
        return None

    def result(self) -> TouchResult:
        h = [None if c is None else float(self.board.height(c) * 1000) for c in self.contacts]
        return TouchResult([n for n, _ in self.targets], self.contacts, h, self.fmax)


def fit_touched(result: TouchResult, board) -> dict:
    """Plane through the contacts vs. the camera plane: offset (mm, + = above), tilt (deg), residuals (mm)."""
    P = np.array([c for c in result.contacts if c is not None], float)
    if len(P) < 3:
        raise ValueError("Fewer than 3 contacts: no plane.")
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c)[2][-1]
    if n @ board.normal < 0:
        n = -n
    d = -float(n @ c)
    tilt = float(np.degrees(np.arccos(np.clip(n @ board.normal, -1, 1))))
    offset = float(board.height(c) * 1000)
    return {"n": n, "d": d, "tilt_deg": tilt, "offset_mm": offset, "residuals_mm": ((P @ n + d) * 1000).tolist(),
            "contacts": P}


def touched_frame(T_camera: np.ndarray, n, d) -> np.ndarray:
    """The board frame moved onto the touched plane: z = touched normal, origin = camera origin projected onto it,
    x = the camera frame's x projected into the plane."""
    n = np.asarray(n, float)
    o = T_camera[:3, 3] - (n @ T_camera[:3, 3] + d) * n
    x = T_camera[:3, 0] - (T_camera[:3, 0] @ n) * n
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(n, x), n]
    T[:3, 3] = o
    return T
