"""Real FR3 backend (pylibfranka).

API used (checked against frankarobotics/libfranka main, pylibfranka/src/pylibfranka.cpp):
    Robot(ip, RealtimeConfig.kEnforce)
    robot.set_collision_behavior(lower_tau[7], upper_tau[7], lower_f[6], upper_f[6])
    robot.set_EE(NE_T_EE[16, column-major]) ; robot.set_load(mass, com[3], inertia[9])
    model = robot.load_model() ; model.coriolis(state) ; model.zero_jacobian(state)
    active = robot.start_torque_control()
    state, period = active.readOnce() ; active.writeOnce(Torques(tau)) ; cmd.motion_finished
    robot.read_once() (no control running) ; robot.stop()

NOT confirmed from the docs: whether O_T_EE / zero_jacobian come back flat
(column-major, like libfranka's std::array) or as 2-D arrays. _as_T / _as_J
accept every layout and VERIFY it (last row of a transform must be 0 0 0 1),
and check_robot.py tests it on the robot before anything moves.

Requirements on the robot side:
  * Desk: Franka Hand selected as end effector (so NE frame = hand TCP).
  * FCI activated, brakes open, user stop released.
  * pylibfranka built against the libfranka version the robot's system needs.
"""
import numpy as np

import config as C
from robot_interface import RobotInterface, RobotState


_T_LAYOUT = None      # (ndim, order) found on the first call; later calls skip the checks (1 kHz loop)


def _as_T(x):
    """4x4 homogeneous transform from whatever pylibfranka returns."""
    global _T_LAYOUT
    a = np.asarray(x, dtype=float)
    if _T_LAYOUT is not None and a.ndim == _T_LAYOUT[0] and a.size == 16:
        T = a.reshape(4, 4, order=_T_LAYOUT[1]) if a.ndim == 1 else a.reshape(4, 4)
        T = T.T if _T_LAYOUT[1] == "T" else T
        if T[3, 0] == 0.0 and T[3, 1] == 0.0 and T[3, 2] == 0.0 and T[3, 3] == 1.0:   # cheap check, still fast
            return T                                       # (a different layout falls through to the full check)
    if a.size != 16:
        raise ValueError(f"expected 16 values for a transform, got shape {a.shape}")
    cands = [(a.reshape(4, 4, order="F"), "F"), (a.reshape(4, 4, order="C"), "C")] if a.ndim == 1 \
        else [(a.reshape(4, 4), "C"), (a.reshape(4, 4).T, "T")]
    for T, order in cands:
        if np.allclose(T[3], [0, 0, 0, 1], atol=1e-6) and \
                np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-3):
            _T_LAYOUT = (a.ndim, order)
            return T
    raise ValueError(f"could not interpret transform layout: {a.ravel()}")


def _as_J(x):
    a = np.asarray(x, dtype=float)
    if a.shape == (6, 7):
        return a
    if a.shape == (7, 6):
        return a.T
    if a.size == 42:
        return a.reshape(6, 7, order="F")          # libfranka std::array: column-major
    raise ValueError(f"unexpected Jacobian shape {a.shape}")


def _colmajor(T):
    return np.asarray(T, float).reshape(-1, order="F").tolist()


DUSTER_COM_FROM_HANDLE_END = 0.0242     # m, from duster.stl (uniform density)


def tool_load():
    """Extra load on the Franka Hand for set_load: (mass, com[3], inertia 3x3), in the
    FLANGE frame (the hand frame is the flange rotated -45 deg about z)."""
    c, s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
    R_flange_hand = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    parts = [(C.DUSTER_MASS, [0, 0, C.DUSTER_HANDLE_END_FROM_FLANGE + DUSTER_COM_FROM_HANDLE_END])]
    if C.CAMERA_ON_HAND:
        parts.append((C.CAMERA_MASS, C.CAMERA_COM_HAND))
    m = sum(p[0] for p in parts)
    r = [R_flange_hand @ np.asarray(p[1], float) for p in parts]
    com = sum(mi * ri for (mi, _), ri in zip(parts, r)) / m
    inertia = np.eye(3) * 1e-5                       # small own inertia + point masses about the COM
    for (mi, _), ri in zip(parts, r):
        d = ri - com
        inertia += mi * (d @ d * np.eye(3) - np.outer(d, d))
    return m, com, inertia


class FrankaRobot(RobotInterface):
    def __init__(self, robot_ip: str, collision_torque=C.REAL["collision_torque"],
                 collision_force=C.REAL["collision_force"]):
        import pylibfranka as plf
        self.plf = plf
        self.robot = plf.Robot(robot_ip, plf.RealtimeConfig.kEnforce)
        self.robot.set_collision_behavior(collision_torque[0], collision_torque[1],
                                          collision_force[0], collision_force[1])
        # EE = duster pad: hand TCP (NE) + DUSTER_PAD_BELOW_TCP along its z axis.
        NE_T_EE = np.eye(4)
        NE_T_EE[2, 3] = C.DUSTER_PAD_BELOW_TCP
        self.robot.set_EE(_colmajor(NE_T_EE))
        # Load = duster (+ D435 and mount); the hand itself is known to the robot via Desk.
        mass, com, inertia = tool_load()
        self.robot.set_load(mass, com.tolist(), inertia.reshape(-1).tolist())
        self.model = self.robot.load_model()
        self.active = None
        self._t = 0.0
        self._last_state = None
        self._need_write = False

    # --- no-motion reads (calibration, checks) -------------------------------
    def read_once(self):
        return self._convert(self.robot.read_once())

    def raw_state(self):
        return self._last_state if self._last_state is not None else self.robot.read_once()

    # --- RobotInterface ------------------------------------------------------
    def start(self):
        self.active = self.robot.start_torque_control()
        self._t = 0.0
        self._failed = False
        self._last_tau = None

    def read_state(self) -> RobotState:
        try:
            state, period = self.active.readOnce()
        except Exception:
            self._failed = True              # robot aborted the motion: don't touch `active` again
            raise
        self._t += period.to_sec()
        self._last_state = state
        self._need_write = True
        return self._convert(state)

    def send_torque(self, tau):
        tau = np.asarray(tau, float).tolist()
        try:
            self.active.writeOnce(self.plf.Torques(tau))
        except Exception:
            self._failed = True
            raise
        self._last_tau = tau
        self._need_write = False

    def time(self):
        return self._t

    def finish(self):
        """End the motion: one last command with motion_finished = True."""
        if self.active is None:
            return
        if getattr(self, "_failed", False):
            # libfranka already ended the motion with an error; another readOnce() here
            # would block forever (seen on the FR3). Just drop the handle.
            self.active = None
            return
        try:
            if not self._need_write:
                self.active.readOnce()
            # Finish with the LAST torque we sent, not zeros: a jump to 0 in one tick is a
            # controller_torque_discontinuity reflex on the FR3 (seen 2026-11-23).
            cmd = self.plf.Torques(self._last_tau if getattr(self, "_last_tau", None) is not None else [0.0] * 7)
            cmd.motion_finished = True
            self.active.writeOnce(cmd)
        except Exception as e:                           # noqa: BLE001
            print(f"[finish] could not end motion cleanly ({e}); calling robot.stop()")
            try:
                self.robot.stop()
            except Exception:                            # noqa: BLE001
                pass
        self.active = None

    def stop(self):
        self.robot.stop()

    def success_rate(self):
        s = self._last_state
        return None if s is None else float(s.control_command_success_rate)

    # ------------------------------------------------------------------------
    def _convert(self, s) -> RobotState:
        T = _as_T(s.O_T_EE)
        F = np.asarray(s.O_F_ext_hat_K, float).ravel()
        return RobotState(
            q=np.asarray(s.q, float).ravel(), dq=np.asarray(s.dq, float).ravel(),
            ee_pos=T[:3, 3].copy(), ee_rot=T[:3, :3].copy(),
            jacobian=_as_J(self.model.zero_jacobian(s)),
            tau_comp=np.asarray(self.model.coriolis(s), float).ravel(),   # NO gravity
            f_ext=F[:3].copy(),
        )
