"""Trajectory generation, planned in the BOARD frame (no path planning needed:
the board is obstacle-free).

A plan is a list of straight segments, each followed with a minimum-jerk time
profile (zero velocity/acceleration at both ends). It returns, for any time t:
    target position (base frame), target orientation, push force (N).
The tool orientation is ramped from the start orientation to "tool axis into
the board" during the first segment, so nothing snaps.
"""
from dataclasses import dataclass

import numpy as np

import config as C
from board import Board
from impedance import rot_error


@dataclass
class Segment:
    start: np.ndarray
    end: np.ndarray
    duration: float
    force_start: float
    force_end: float


def _min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _rotvec_to_R(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class Plan:
    def __init__(self, R_start, R_target):
        self.segments = []
        self.R0 = R_start
        self.R1 = R_target
        self._w = rot_error(R_target, R_start)       # world-frame rotation R0 -> R1

    def line(self, a, b, speed, f0=0.0, f1=0.0, min_t=0.5):
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = max(1.875 * np.linalg.norm(b - a) / speed, min_t)  # min-jerk peak = 1.875 x avg
        self.segments.append(Segment(a, b, t, f0, f1))
        return self

    def wait(self, p, seconds, f0=0.0, f1=0.0):
        return self.line(p, p, 1.0, f0, f1, min_t=seconds)

    @property
    def duration(self):
        return float(sum(s.duration for s in self.segments))

    @property
    def end(self):
        return self.segments[-1].end

    def __call__(self, t):
        t = min(max(t, 0.0), self.duration)
        for i, seg in enumerate(self.segments):
            if t <= seg.duration or i == len(self.segments) - 1:
                s = _min_jerk(min(t / seg.duration, 1.0))
                pos = seg.start + s * (seg.end - seg.start)
                force = seg.force_start + s * (seg.force_end - seg.force_start)
                if i == 0:                            # orientation ramp in segment 0
                    R = _rotvec_to_R(s * self._w) @ self.R0
                else:
                    R = self.R1
                return pos, R, force
            t -= seg.duration


def zigzag_uv(u_range, v_range, contact_width, max_spacing):
    """Pad-centre waypoints (board u, v) that clean the whole rectangle.
    The path is inset by half the contact width so the edges get wiped too.
    Stripes run along u; spacing is evened out to <= max_spacing."""
    half = contact_width / 2
    u0, u1 = u_range[0] + half, u_range[1] - half
    v0, v1 = v_range[0] + half, v_range[1] - half
    if u1 <= u0 or v1 < v0:
        raise ValueError("wipe area smaller than the pad contact width")
    n = int(np.ceil((v1 - v0) / max_spacing)) + 1 if v1 > v0 else 1
    pts = []
    for k, v in enumerate(np.linspace(v0, v1, n)):
        us = (u0, u1) if k % 2 == 0 else (u1, u0)
        pts += [(us[0], v), (us[1], v)]
    return pts


def hold_plan(pos, R, seconds):
    return Plan(R, R).wait(pos, seconds)


def probe_plan(pos, R, seconds, lift=0.05, speed=0.03):
    """'hold' mode: hold, lift `lift` m straight up (base z) slowly, hold, come
    back, hold. After each move the spring must pull the arm against joint
    friction, so the resting offsets tell you how big the friction offset is."""
    up = np.asarray(pos, float) + [0, 0, lift]
    hold = max(seconds / 2, 2.0)
    plan = Plan(R, R).wait(pos, 1.0).line(pos, up, speed).wait(up, hold)
    t_up = plan.duration
    plan.line(up, pos, speed).wait(pos, hold)
    plan.settle_times = (t_up, plan.duration)        # ends of the two holds
    return plan


def board_plan(board: Board, start_pos, R_start, mode,
               push=C.CONTACT_FORCE, u_range=C.WIPE_U, v_range=C.WIPE_V, speed_scale=1.0, pts=None):
    """mode 'hover': trace the zigzag HOVER_HEIGHT above the board, no contact.
       mode 'wipe' : land gently, press `push` N, zigzag, unload, lift.
    pts: own pad-centre waypoints [(u, v), ...] (e.g. from the camera) instead of the zigzag
    over u_range x v_range; the pad stays pressed between consecutive points."""
    if pts is None:
        pts = zigzag_uv(u_range, v_range, C.PAD_CONTACT_WIDTH, C.STRIPE_SPACING)
    B = board.to_base
    travel, wipe, vert = (C.TRAVEL_SPEED * speed_scale, C.WIPE_SPEED * speed_scale, 0.05 * speed_scale)
    plan = Plan(R_start, board.tool_rotation(R_start))
    first, last = pts[0], pts[-1]

    plan.line(start_pos, B(*first, C.ENTRY_HEIGHT), travel, min_t=1.5)
    if mode == "hover":
        h = C.HOVER_HEIGHT
        plan.line(B(*first, C.ENTRY_HEIGHT), B(*first, h), vert)
        for a, b in zip(pts[:-1], pts[1:]):
            plan.line(B(*a, h), B(*b, h), wipe)
        plan.line(B(*last, h), B(*last, C.ENTRY_HEIGHT), vert)
    elif mode == "wipe":
        plan.line(B(*first, C.ENTRY_HEIGHT), B(*first, C.APPROACH_HEIGHT), vert)
        plan.line(B(*first, C.APPROACH_HEIGHT), B(*first, 0.0), C.APPROACH_SPEED)  # creep, no push
        plan.wait(B(*first, 0.0), C.PRESS_TIME, 0.0, push)                          # press in place
        for a, b in zip(pts[:-1], pts[1:]):
            plan.line(B(*a, 0.0), B(*b, 0.0), wipe, push, push)
        plan.wait(B(*last, 0.0), C.PRESS_TIME, push, 0.0)                           # unload in place
        plan.line(B(*last, 0.0), B(*last, C.APPROACH_HEIGHT), C.APPROACH_SPEED)
        plan.line(B(*last, C.APPROACH_HEIGHT), B(*last, C.ENTRY_HEIGHT), vert)
    else:
        raise ValueError(mode)
    return plan
