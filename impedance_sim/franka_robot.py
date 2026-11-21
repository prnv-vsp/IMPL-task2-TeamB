"""Real FR3 backend (pylibfranka) -- SKELETON, NOT TESTED.

This file only shows how the real robot maps onto RobotInterface, so that
impedance.py / trajectory.py run unchanged. It must be filled in and checked
against the pylibfranka version installed on the lab PC (API names differ
between versions) before it is ever run on the robot.

Mapping (libfranka RobotState field -> our RobotState):
    q, dq           <- state.q, state.dq
    ee_pos, ee_rot  <- state.O_T_EE (4x4, COLUMN-major, flat 16 values)
                       NOTE: set the wiping tool's EE offset in Desk so that
                       O_T_EE is the pad surface (like the sim's 'tcp' site).
    jacobian        <- model.zero_jacobian(Frame.EndEffector, state) (6x7, column-major)
    tau_comp        <- model.coriolis(state)   # NOT gravity: robot adds that itself

Differences vs sim to remember:
  * Do not add gravity (the FR3 compensates it internally).
  * Contact force: use state.O_F_ext_hat_K (estimated, base frame) instead of
    MuJoCoRobot.board_contact_force().
  * Torque-rate limit (config.DTAU_MAX) and torque limits stay ON.
  * Set collision thresholds above CONTACT_FORCE, or the reflex will stop the robot.
  * Start with lower gains than in sim and an E-stop in hand.
"""
import numpy as np

from robot_interface import RobotInterface, RobotState


class FrankaRobot(RobotInterface):
    def __init__(self, robot_ip: str):
        raise NotImplementedError(
            "FrankaRobot is an untested skeleton. Fill it in on the lab PC "
            "against the installed pylibfranka version (see module docstring).")
        # Rough shape (check names against your pylibfranka):
        # import pylibfranka
        # self.robot = pylibfranka.Robot(robot_ip)
        # self.model = self.robot.load_model()
        # self.ctrl = self.robot.start_torque_control()   # read/write each 1 ms
        # self._t = 0.0

    def read_state(self) -> RobotState:
        # state, period = self.ctrl.readOnce(); self._t += period
        # T = np.array(state.O_T_EE).reshape(4, 4, order="F")
        # J = np.array(self.model.zero_jacobian(..., state)).reshape(6, 7, order="F")
        # return RobotState(q=np.array(state.q), dq=np.array(state.dq),
        #                   ee_pos=T[:3, 3], ee_rot=T[:3, :3], jacobian=J,
        #                   tau_comp=np.array(self.model.coriolis(state)))
        raise NotImplementedError

    def send_torque(self, tau: np.ndarray) -> None:
        # self.ctrl.writeOnce(pylibfranka.Torques(tau.tolist()))
        raise NotImplementedError

    def time(self) -> float:
        raise NotImplementedError
