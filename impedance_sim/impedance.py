"""Cartesian impedance controller (same structure as libfranka's
cartesian_impedance_control example). Pure numpy, robot-agnostic."""
import numpy as np

import config as C
from robot_interface import RobotState


def rot_error(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Axis-angle vector (base frame) rotating R towards R_des."""
    R_err = R_des @ R.T
    angle = np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R_err[2, 1] - R_err[1, 2],
                     R_err[0, 2] - R_err[2, 0],
                     R_err[1, 0] - R_err[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


class CartesianImpedance:
    def __init__(self, q_nullspace, gain_scale=1.0, ki=C.KI_TRANS, rot_gain_scale=None):
        rot_scale = gain_scale if rot_gain_scale is None else rot_gain_scale
        k = np.concatenate([C.K_TRANS * gain_scale, C.K_ROT * rot_scale])
        self.K = np.diag(k)
        self.D = np.diag(2 * np.sqrt(k))                  # critical damping (unit mass)
        self.q_ns = np.asarray(q_nullspace, dtype=float)
        self.k_ns = C.K_NULLSPACE * gain_scale
        self.ki = ki
        self.f_int = np.zeros(3)
        self.tau_prev = None

    def compute(self, s: RobotState, pos_des, R_des, push=0.0, normal=None, spring=True):
        """Joint torques for this tick.

        push:   force (N) pressing INTO the board along -normal.
        spring: False = gravity/Coriolis compensation only ('float' mode).
        """
        if self.tau_prev is None:                # ramp from "do nothing", never jump
            self.tau_prev = s.tau_comp.copy()
        if not spring:
            return self._limit(s.tau_comp.copy())
        J = s.jacobian
        err = np.concatenate([pos_des - s.ee_pos, rot_error(R_des, s.ee_rot)])
        vel = J @ s.dq

        # Integral on position error (anti-windup by clamping). While pushing,
        # only the in-plane error is integrated and the normal part fades out,
        # so only `push` presses on the board.
        if self.ki > 0:
            e = err[:3]
            if push > 0 and normal is not None:
                e = e - (e @ normal) * normal
                f_n = (self.f_int @ normal) * normal
                self.f_int -= f_n * (C.DT / C.I_DECAY_TIME)
            self.f_int += self.ki * e * C.DT
            self.f_int = np.clip(self.f_int, -C.I_FORCE_MAX, C.I_FORCE_MAX)

        wrench = self.K @ err - self.D @ vel
        wrench[:3] += self.f_int
        if push > 0 and normal is not None:
            wrench[:3] -= push * normal
        tau = J.T @ wrench

        # Nullspace: keep the elbow near q_ns without disturbing the TCP.
        # pinv(J).T == solve(J J^T, J) for a full-rank J, but ~3x cheaper per 1 ms tick (Yash's handoff)
        N = np.eye(7) - J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), J)
        tau += N @ (self.k_ns * (self.q_ns - s.q) - 2 * np.sqrt(self.k_ns) * s.dq)

        return self._limit(tau + s.tau_comp)

    def _limit(self, tau):
        # The real FR3 aborts on torque jumps > 1000 Nm/s; enforce it here too.
        if self.tau_prev is not None:
            tau = self.tau_prev + np.clip(tau - self.tau_prev, -C.DTAU_MAX, C.DTAU_MAX)
        tau = np.clip(tau, -C.TAU_MAX, C.TAU_MAX)
        self.tau_prev = tau
        return tau
