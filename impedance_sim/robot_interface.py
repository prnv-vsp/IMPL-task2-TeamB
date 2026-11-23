"""The swap layer: controller/trajectory code only talks to this interface.

MuJoCoRobot (sim_robot.py) and FrankaRobot (franka_robot.py) both implement it,
so the same control code runs in simulation and on the real FR3.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class RobotState:
    q: np.ndarray           # (7,) joint angles
    dq: np.ndarray          # (7,) joint velocities
    ee_pos: np.ndarray      # (3,) pad centre (tool-centre-point), base frame
    ee_rot: np.ndarray      # (3,3) TCP orientation, base frame (z = tool axis)
    jacobian: np.ndarray    # (6,7) [linear; angular] TCP Jacobian, base frame
    tau_comp: np.ndarray    # (7,) torque the controller must ADD itself
                            #   sim:  gravity + Coriolis
                            #   real: Coriolis only (robot adds gravity)
    f_ext: np.ndarray       # (3,) external force on the tool, base frame
                            #   sim: contact force; real: O_F_ext_hat_K (estimate)


class RobotInterface(ABC):
    @abstractmethod
    def read_state(self) -> RobotState:
        """Get the current robot state (called once per 1 ms tick)."""

    @abstractmethod
    def send_torque(self, tau: np.ndarray) -> None:
        """Command joint torques for this tick."""

    @abstractmethod
    def time(self) -> float:
        """Seconds since control started."""

    def start(self) -> None:
        """Begin torque control (real robot: start_torque_control)."""

    def finish(self) -> None:
        """End torque control cleanly (real robot: motion_finished)."""
