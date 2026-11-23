"""Joint-space moves with the robot's OWN joint position controller (no Python impedance loop).

Used for "Go to home pose". libfranka's start_joint_position_control(JointImpedance) tracks the joint angles we send
every 1 ms; we only send a smooth minimum-jerk path from where the arm is to the target. Stopping slows the path
parameter down to zero over STOP_S instead of halting at once (a jump in the commanded velocity is a reflex).
"""
from __future__ import annotations

import numpy as np

PEAK_SPEED = 0.3            # rad/s, fastest joint at the middle of the move
MIN_DURATION = 2.0          # s
MAX_STEP = np.pi            # rad: refuse to swing one joint further than this in one move
STOP_S = 0.5                # s to slow down after a stop request


def duration(q0, q1, peak=PEAK_SPEED) -> float:
    """Min-jerk peak speed = 1.875 x average: the fastest joint stays at `peak`."""
    return max(MIN_DURATION, 1.875 * float(np.max(np.abs(np.asarray(q1) - np.asarray(q0)))) / peak)


def check(q0, q1, limits_deg) -> list[str]:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    problems = []
    big = np.abs(q1 - q0) > MAX_STEP
    if big.any():
        problems.append("joint " + ", ".join(str(i + 1) for i in np.nonzero(big)[0]) + " would turn more than 180°")
    for i, (v, (lo, hi)) in enumerate(zip(np.degrees(q1), limits_deg)):
        if not lo + 2 <= v <= hi - 2:
            problems.append(f"target joint {i + 1} at {v:.1f}° is too close to its limit ({lo:g}..{hi:g})")
    return problems


class MinJerkPath:
    """q(t) from q0 to q1; `stop(t)` makes it slow down smoothly from that moment."""

    def __init__(self, q0, q1, T):
        self.q0, self.q1, self.T = np.asarray(q0, float), np.asarray(q1, float), float(T)
        self.tau = 0.0              # path parameter in seconds of the nominal profile
        self.rate = 1.0             # d(tau)/dt: 1 normal, falls to 0 after a stop request
        self.t_stop = None

    def stop(self, t):
        if self.t_stop is None:
            self.t_stop = t

    def step(self, t, dt):
        """Advance by dt (seconds of robot time). Returns (q, finished)."""
        if self.t_stop is not None:
            x = min((t - self.t_stop) / STOP_S, 1.0)
            self.rate = 0.5 * (1.0 + np.cos(np.pi * x))         # smooth 1 -> 0, no step in acceleration
        self.tau = min(self.tau + self.rate * dt, self.T)
        s = self.tau / self.T
        mj = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        finished = self.tau >= self.T or (self.t_stop is not None and self.rate <= 0.0)
        return self.q0 + mj * (self.q1 - self.q0), finished

    @property
    def progress(self) -> float:
        return self.tau / self.T
