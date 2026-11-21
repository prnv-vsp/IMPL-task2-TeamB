"""Cartesian impedance controller (same structure as libfranka's
cartesian_impedance_control example). Pure numpy, robot-agnostic."""
import numpy as np

import config as C
from robot_interface import RobotState


def _rot_error(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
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
    def __init__(self, q_nullspace=C.Q_START):
        self.K = np.diag(np.concatenate([C.K_TRANS, C.K_ROT]))
        self.D = np.diag(2 * np.sqrt(np.concatenate([C.K_TRANS, C.K_ROT])))
        self.q_ns = np.asarray(q_nullspace, dtype=float)
        self.k_ns = C.K_NULLSPACE
        self.f_int = np.zeros(3)          # integral force on translation
        self.tau_prev = None

    def compute(self, s: RobotState, pos_des, R_des, force_des=np.zeros(3)):
        """Return joint torques for this tick.

        force_des: extra feed-forward force on the tool (base frame), e.g.
                   [0, 0, -10] to push 10 N into the board.
        """
        J = s.jacobian
        err = np.concatenate([pos_des - s.ee_pos, _rot_error(R_des, s.ee_rot)])
        vel = J @ s.dq

        # Integral action (anti-windup by clamping). On axes with a commanded
        # contact force it bleeds off, so only force_des pushes on the board.
        pushing = np.abs(force_des) > 1e-6
        self.f_int[~pushing] += C.KI_TRANS * err[:3][~pushing] * C.DT
        self.f_int[pushing] *= 1.0 - C.DT / C.I_DECAY_TIME
        self.f_int = np.clip(self.f_int, -C.I_FORCE_MAX, C.I_FORCE_MAX)

        wrench = self.K @ err - self.D @ vel
        wrench[:3] += force_des + self.f_int
        tau_task = J.T @ wrench

        # Nullspace: keep the elbow near q_ns without disturbing the TCP.
        J_pinv = np.linalg.pinv(J)
        N = np.eye(7) - J.T @ J_pinv.T
        tau_ns = N @ (self.k_ns * (self.q_ns - s.q) - 2 * np.sqrt(self.k_ns) * s.dq)

        tau = tau_task + tau_ns + s.tau_comp
        return self._limit(tau)

    def _limit(self, tau):
        # The real FR3 aborts on torque jumps > 1000 Nm/s; enforce it here too.
        if self.tau_prev is not None:
            tau = self.tau_prev + np.clip(tau - self.tau_prev, -C.DTAU_MAX, C.DTAU_MAX)
        tau = np.clip(tau, -C.TAU_MAX, C.TAU_MAX)
        self.tau_prev = tau
        return tau
