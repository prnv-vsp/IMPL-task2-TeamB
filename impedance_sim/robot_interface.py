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
    ee_pos: np.ndarray      # (3,) tool-centre-point position, base frame
    ee_rot: np.ndarray      # (3,3) TCP orientation, base frame
    jacobian: np.ndarray    # (6,7) [linear; angular] TCP Jacobian, base frame
    tau_comp: np.ndarray    # (7,) torque the controller must ADD itself
                            #   sim:  gravity + Coriolis
                            #   real: Coriolis only (robot adds gravity)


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
