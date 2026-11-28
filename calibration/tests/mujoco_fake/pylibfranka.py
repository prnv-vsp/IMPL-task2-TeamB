"""TEST ONLY: fake pylibfranka with joint-position and Cartesian-velocity control, on MuJoCo.

Pranav's fake (../impedance_sim/tests/fake_pylibfranka, next to this calibration/ folder)
gives the MuJoCo world (FR3 + Franka Hand + attachments + duster + board, real contact) and
torque control. This adds the two motion modes tcp_calibration.py uses, by emulating the
FR3's internal controllers in torque:
  * start_joint_position_control: tracks the commanded joints (computed torque, 40 rad/s),
  * start_cartesian_velocity_control(CartesianImpedance): integrates the commanded velocity
    into a target pose and follows it with the Cartesian impedance set by
    set_cartesian_impedance (D = 2 sqrt(K), + nullspace, like libfranka's example).
O_F_ext_hat_K is MuJoCo's exact pad-board contact force (no estimation noise).

    PYTHONPATH=$PWD/tests/mujoco_fake python3 tcp_calibration.py ...     (run in calibration/)
    IMPEDANCE_SIM=<path to impedance_sim>   (default: ../impedance_sim next to calibration/)
    FAKE_FRANKA_TOOL=pen                     pen in the hand (default: the duster)
    FAKE_FRANKA_VIEW=1                       MuJoCo viewer
"""
import importlib.util
import os
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(os.environ.get('IMPEDANCE_SIM', Path(__file__).resolve().parents[3] / 'impedance_sim'))
_spec = importlib.util.spec_from_file_location('_fake_franka_base', SIM / 'tests' / 'fake_pylibfranka' / 'pylibfranka.py')
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

C = _base.C
RealtimeConfig, Duration, Torques, RobotState = _base.RealtimeConfig, _base.Duration, _base.Torques, _base.RobotState
Gripper, GripperState = _base.Gripper, _base.GripperState
FAKE = True


class ControllerMode:
    JointImpedance = 'JointImpedance'
    CartesianImpedance = 'CartesianImpedance'


class JointPositions:
    def __init__(self, q):
        assert len(q) == 7
        self.q = np.asarray(q, float)
        self.motion_finished = False


class CartesianVelocities:
    def __init__(self, v):
        assert len(v) == 6
        self.O_dP_EE = np.asarray(v, float)
        self.motion_finished = False


def _skew_exp(w, dt):
    a = np.linalg.norm(w) * dt
    if a < 1e-12:
        return np.eye(3)
    k = w / np.linalg.norm(w)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class _MotionControl:
    def __init__(self, robot, kind):
        self.r, self.w, self.kind, self.finished = robot, robot.w, kind, False
        self.q_d = self.w.d.qpos[:7].copy()
        self.q_ns = self.q_d.copy()
        self.T_d = self.w.ee().copy()
        self.tau_prev = np.zeros(7)

    def readOnce(self):
        s = self.w.state()
        s.q_d = self.q_d.copy()
        return s, Duration(C.DT)

    def _mass(self):
        M = np.zeros((self.w.m.nv, self.w.m.nv))
        mujoco.mj_fullM(self.w.m, M, self.w.d.qM)
        return M[:7, :7]

    def writeOnce(self, cmd):
        if self.finished:
            raise RuntimeError('fake: writeOnce after motion_finished')
        if cmd.motion_finished:
            self.finished = True
        q, dq = self.w.d.qpos[:7].copy(), self.w.d.qvel[:7].copy()
        if self.kind == 'joint':
            dq_d = (cmd.q - self.q_d) / C.DT
            self.q_d = cmd.q.copy()
            w0 = 40.0
            tau = self._mass() @ (w0**2 * (self.q_d - q) + 2 * w0 * (dq_d - dq)) + self.w.coriolis()
        else:
            v = cmd.O_dP_EE
            self.T_d[:3, 3] += v[:3] * C.DT
            self.T_d[:3, :3] = _skew_exp(v[3:], C.DT) @ self.T_d[:3, :3]
            T, J = self.w.ee(), self.w.jacobian()
            R_err = self.T_d[:3, :3] @ T[:3, :3].T
            e_rot = 0.5 * np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]])
            err = np.r_[self.T_d[:3, 3] - T[:3, 3], e_rot]
            # libfranka: the stiffness is per axis of the stiffness frame K (here = the end effector)
            R6 = np.kron(np.eye(2), T[:3, :3])
            K = np.asarray(self.r.K_cart, float)
            Kb, Db = R6 @ np.diag(K) @ R6.T, R6 @ np.diag(2 * np.sqrt(K)) @ R6.T
            wrench = Kb @ err + Db @ (v - J @ dq)                    # spring to the target + damping
            N = np.eye(7) - J.T @ np.linalg.pinv(J).T
            tau = J.T @ wrench + N @ (10.0 * (self.q_ns - q) - 2 * np.sqrt(10.0) * dq) + self.w.coriolis()
        tau = self.tau_prev + np.clip(tau - self.tau_prev, -C.DTAU_MAX, C.DTAU_MAX)    # FR3 torque-rate limit
        self.tau_prev = np.clip(tau, -C.TAU_MAX, C.TAU_MAX)
        self.w.step(self.tau_prev)


class Robot(_base.Robot):
    def __init__(self, ip, realtime_config=RealtimeConfig.kEnforce):
        super().__init__(ip, realtime_config)
        self.K_cart = [3000.0, 3000.0, 3000.0, 300.0, 300.0, 300.0]     # libfranka default

    def set_joint_impedance(self, K):
        assert len(K) == 7
        self.calls.append(('set_joint_impedance', K))

    def set_cartesian_impedance(self, K):
        assert len(K) == 6
        self.K_cart = list(K)
        self.calls.append(('set_cartesian_impedance', K))

    def start_joint_position_control(self, mode):
        return _MotionControl(self, 'joint')

    def start_cartesian_velocity_control(self, mode):
        assert mode == ControllerMode.CartesianImpedance
        return _MotionControl(self, 'cartesian')
