"""Read the FR3's pose without moving it: joint angles, flange/TCP pose, gripper. pylibfranka, FCI on.

    .venv/bin/python -m erasebot.robot.pose 172.16.0.2        # prints the pose 5 times a second, Ctrl-C ends

PoseMonitor does the same in a background thread for the UI. Only reads (robot.read_once), never commands.
The robot accepts one FCI client at a time: stop the monitor before a job runs on the real robot.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Pose:
    q_deg: list[float]                 # joint angles, degrees
    position: list[float]              # O_T_EE translation, metres (base frame); EE as set in Desk
    rpy_deg: list[float]               # roll, pitch, yaw of O_T_EE, degrees
    tool_down_deg: float               # angle between the tool z axis and straight down
    f_ext: list[float]                 # estimated external force on the EE, N (base frame)
    mode: str                          # robot mode (e.g. Idle, Move, Guiding, Reflex, UserStopped)
    gripper_mm: float | None = None    # finger opening, if the gripper answers
    stamp: float = 0.0
    errors: str = ""                   # why the last motion stopped (last_motion_errors), if it did


def _T(x):
    a = np.asarray(x, float).ravel()
    T = a.reshape(4, 4, order="F")                           # libfranka: column-major
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        T = a.reshape(4, 4)
    return T


def _rpy(R):
    pitch = np.arcsin(-np.clip(R[2, 0], -1, 1))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.degrees([roll, pitch, yaw])


EXPLAIN = {
    "cartesian_reflex": "collision: force at the hand above the limit (contact, or pushed too hard)",
    "joint_reflex": "collision: a joint torque above the limit",
    "communication_constraints_violation": "the control loop was too slow / missed packets (real-time?)",
    "joint_velocity_violation": "a joint moved too fast",
    "cartesian_velocity_violation": "the hand moved too fast",
    "power_limit_violation": "power limit (moved too fast / too much force)",
    "joint_position_limits_violation": "a joint at its limit",
    "self_collision_avoidance_violation": "the arm would hit itself",
    "controller_torque_discontinuity": "torque command jumped",
    "instability_detected": "the controller oscillated",
}


def errors_text(errors) -> str:
    """Active robot error flags as text ('' if none), e.g. from state.last_motion_errors."""
    if errors is None:
        return ""
    active = [n for n in dir(errors) if not n.startswith("_") and getattr(errors, n, False) is True]
    return "; ".join(f"{n} ({EXPLAIN[n]})" if n in EXPLAIN else n for n in active)


def mode_name(state) -> str:
    return str(getattr(state, "robot_mode", "")).rsplit(".", 1)[-1]


def recover_if_needed(robot, log=print) -> bool:
    """If the robot sits in Reflex (a safety reflex stopped the last motion): log why and acknowledge it.
    `robot` is a pylibfranka.Robot. Returns True if a recovery was done."""
    s = robot.read_once()
    if mode_name(s) != "Reflex":
        return False
    log(f"robot was in Reflex after the last motion: {errors_text(s.last_motion_errors) or 'no reason given'}")
    robot.automatic_error_recovery()
    log(f"error recovery done, robot mode now {mode_name(robot.read_once())}")
    return True


def to_pose(state, gripper_width=None) -> Pose:
    T = _T(state.O_T_EE)
    down = np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1)))
    mode = mode_name(state)
    return Pose(q_deg=np.degrees(np.asarray(state.q, float)).round(2).tolist(),
                position=T[:3, 3].round(4).tolist(), rpy_deg=_rpy(T[:3, :3]).round(1).tolist(),
                tool_down_deg=round(float(down), 1),
                f_ext=np.asarray(state.O_F_ext_hat_K, float).ravel()[:3].round(2).tolist(),
                mode=mode, gripper_mm=None if gripper_width is None else round(gripper_width * 1000, 1),
                stamp=time.time(), errors=errors_text(getattr(state, "last_motion_errors", None)))


def connect(ip: str):
    import pylibfranka as plf
    robot = plf.Robot(ip, plf.RealtimeConfig.kIgnore)        # reading only: no real-time loop needed
    try:
        gripper = plf.Gripper(ip)
    except Exception:                                        # no hand, or the hand is busy: pose only
        gripper = None
    return robot, gripper


class PoseMonitor:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.pose: Pose | None = None
        self.raw = None                    # last pylibfranka RobotState (for the board calibration)
        self.error: str | None = None
        self.ip: str | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, ip: str, hz: float = 10.0):
        self.stop()
        self._stop.clear()
        self.ip, self.error, self.pose = ip, None, None
        self._thread = threading.Thread(target=self._loop, args=(ip, hz), name="pose", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None

    def _loop(self, ip, hz):
        try:
            robot, gripper = connect(ip)
            while not self._stop.is_set():
                width = None
                if gripper is not None:
                    try:
                        width = gripper.read_once().width
                    except Exception:
                        gripper = None
                raw = robot.read_once()
                pose = to_pose(raw, width)
                with self._lock:
                    self.pose, self.raw = pose, raw
                time.sleep(1.0 / hz)
        except Exception as exc:
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"


MONITOR = PoseMonitor()


def main():
    ip = sys.argv[1] if len(sys.argv) > 1 else "172.16.0.2"
    robot, gripper = connect(ip)
    print(f"connected to {ip} (read only). Ctrl-C ends.")
    try:
        while True:
            width = gripper.read_once().width if gripper is not None else None
            p = to_pose(robot.read_once(), width)
            print(f"q [deg] {p.q_deg}\n  EE xyz [m] {p.position}  rpy [deg] {p.rpy_deg}  "
                  f"tool vs down {p.tool_down_deg} deg  F_ext [N] {p.f_ext}  mode {p.mode}"
                  + (f"  gripper {p.gripper_mm} mm" if p.gripper_mm is not None else ""))
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
