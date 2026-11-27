"""FAKE pylibfranka for testing on a laptop. NEVER used on the real robot.

Mimics the parts of the pylibfranka API that franka_robot.py uses, backed by
the MuJoCo sim, so run_real.py / check_robot.py / calibrate_manual.py can be
exercised through exactly the code path the robot will use. It behaves like
the real FR3 where that matters for our code:
  * the robot adds gravity itself (we only send the extra torque)
  * O_T_EE is the hand TCP (NE) transformed by set_EE, flat, column-major
  * zero_jacobian is for that EE point, returned as a (6, 7) array
  * O_F_ext_hat_K = external force on the tool (here: exact contact force)
  * readOnce() returns (state, Duration(1 ms))
Set FAKE_FRANKA_VIEW=1 to watch it in the MuJoCo viewer, FAKE_FRANKA_TOOL=pen for the pen.
"""
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                      # noqa: E402
from board import Board                 # noqa: E402
from sim_robot import FINGER_QPOS, build_model, grip_width_for, init_data, width_to_ctrl   # noqa: E402

FAKE = True
# Pad ~20 cm above the middle of the sim board, tool pointing down.
Q_ABOVE_BOARD = [-0.3963, 0.0976, -0.4581, -2.2466, 0.056, 2.337, -0.1046]


class RealtimeConfig:
    kEnforce = "kEnforce"
    kIgnore = "kIgnore"


class Duration:
    def __init__(self, s):
        self._s = s

    def to_sec(self):
        return self._s


class Torques:
    def __init__(self, tau):
        assert len(tau) == 7
        self.tau_J = np.asarray(tau, float)
        self.motion_finished = False


class RobotState:
    pass


class _World:
    """One MuJoCo world shared by Robot and Model."""
    def __init__(self):
        board = Board.load(os.environ.get("FAKE_FRANKA_BOARD", C.SIM_BOARD_YAML))
        tool = os.environ.get("FAKE_FRANKA_TOOL", "duster")          # or "pen"
        self.m = build_model(board, tool)
        self.d = mujoco.MjData(self.m)
        # Start like a user would leave it: guided by hand to ~20 cm above the board.
        q0 = os.environ.get("FAKE_FRANKA_Q")
        init_data(self.m, self.d, [float(v) for v in q0.split(",")] if q0 else Q_ABOVE_BOARD,
                  grip_width_for(tool))
        self.board = board
        self.hand_tcp = self.m.site("hand_tcp").id
        self.pad = self.m.geom("pad").id
        self.board_geom = self.m.geom("board").id
        self.NE_T_EE = np.eye(4)
        self.viewer = None
        if os.environ.get("FAKE_FRANKA_VIEW") == "1":
            from mujoco import viewer as mj_viewer
            self.viewer = mj_viewer.launch_passive(self.m, self.d)
            self.t_wall0 = time.perf_counter()

    def ee(self):
        T_ne = np.eye(4)
        T_ne[:3, :3] = self.d.site_xmat[self.hand_tcp].reshape(3, 3)
        T_ne[:3, 3] = self.d.site_xpos[self.hand_tcp]
        return T_ne @ self.NE_T_EE

    def state(self):
        s = RobotState()
        s.q = self.d.qpos[:7].copy()
        s.dq = self.d.qvel[:7].copy()
        s.O_T_EE = self.ee().reshape(-1, order="F").copy()          # flat, column-major
        f, f6 = 0.0, np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if {c.geom1, c.geom2} == {self.pad, self.board_geom}:
                mujoco.mj_contactForce(self.m, self.d, i, f6)
                f += f6[0]
        s.O_F_ext_hat_K = np.concatenate([self.board.normal * f, np.zeros(3)])
        s.control_command_success_rate = 1.0
        s.time = self.d.time
        s._world_time = self.d.time
        return s

    def step(self, tau):
        gravity = self._gravity()
        self.d.ctrl[:7] = np.clip(tau + gravity, -C.TAU_MAX, C.TAU_MAX)   # robot adds gravity
        mujoco.mj_step(self.m, self.d)
        if self.viewer is not None and int(round(self.d.time * 1000)) % 16 == 0:
            self.viewer.sync()
            lag = self.d.time - (time.perf_counter() - self.t_wall0)
            if lag > 0:
                time.sleep(lag)

    def _gravity(self):
        qvel = self.d.qvel.copy()
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        g = self.d.qfrc_bias[:7].copy()
        self.d.qvel[:] = qvel
        mujoco.mj_forward(self.m, self.d)
        return g

    def coriolis(self):
        return self.d.qfrc_bias[:7].copy() - self._gravity()

    def jacobian(self):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        point = self.ee()[:3, 3]
        mujoco.mj_jac(self.m, self.d, jp, jr, point, self.m.site_bodyid[self.hand_tcp])
        return np.vstack([jp[:, :7], jr[:, :7]])


_world = None


def _get_world():
    global _world
    if _world is None:
        _world = _World()
    return _world


class Model:
    def __init__(self, w):
        self.w = w

    def coriolis(self, state):
        return self.w.coriolis()

    def gravity(self, state):
        return self.w._gravity()

    def zero_jacobian(self, *args):
        return self.w.jacobian()


class ActiveControl:
    def __init__(self, w):
        self.w = w
        self.finished = False

    def readOnce(self):
        return self.w.state(), Duration(C.DT)

    def writeOnce(self, cmd):
        if self.finished:
            raise RuntimeError("fake: writeOnce after motion_finished")
        if cmd.motion_finished:
            self.finished = True
        self.w.step(cmd.tau_J)


class Robot:
    def __init__(self, ip, realtime_config=RealtimeConfig.kEnforce):
        print(f"[FAKE pylibfranka] pretending to connect to {ip} (MuJoCo underneath)")
        self.w = _get_world()
        self.calls = []

    def set_collision_behavior(self, *a):
        assert [len(x) for x in a] == [7, 7, 6, 6]
        self.calls.append(("set_collision_behavior", a))

    def set_EE(self, NE_T_EE):
        assert len(NE_T_EE) == 16
        self.w.NE_T_EE = np.asarray(NE_T_EE, float).reshape(4, 4, order="F")
        self.calls.append(("set_EE", NE_T_EE))

    def set_load(self, mass, com, inertia):
        assert len(com) == 3 and len(inertia) == 9
        self.calls.append(("set_load", mass, com))

    def load_model(self):
        return Model(self.w)

    def start_torque_control(self):
        return ActiveControl(self.w)

    def read_once(self):
        return self.w.state()

    def stop(self):
        pass

    def automatic_error_recovery(self):
        pass

    # --- test-only helper (does not exist on the real robot) ------------------
    def _fake_set_q(self, q):
        self.w.d.qpos[:7] = q
        self.w.d.qvel[:] = 0
        mujoco.mj_forward(self.w.m, self.w.d)


class GripperState:
    pass


class Gripper:
    """Fake franka::Gripper. Calls block until done, like the real one. The object
    between the fingers is the duster handle (closed width C.GRIP_WIDTH). In the sim
    the duster stays fixed to the hand even when the gripper opens."""
    def __init__(self, ip):
        print(f"[FAKE pylibfranka] gripper at {ip}")
        self.w = _get_world()
        self.grasped = True                     # starts closed on the duster

    def _set(self, width):
        self.w.d.qpos[FINGER_QPOS] = width / 2
        self.w.d.ctrl[7] = width_to_ctrl(width)
        mujoco.mj_forward(self.w.m, self.w.d)

    def homing(self):
        self._set(0.08)
        self.grasped = False
        return True

    def move(self, width, speed):
        assert 0 <= width <= 0.08 and speed > 0
        self._set(width)
        self.grasped = False
        return True

    def grasp(self, width, speed, force, epsilon_inner=0.005, epsilon_outer=0.005):
        assert speed > 0 and 0 < force <= 70
        self._set(C.GRIP_WIDTH)                 # fingers stop on the handle
        self.grasped = width - epsilon_inner <= C.GRIP_WIDTH <= width + epsilon_outer
        return self.grasped

    def read_once(self):
        g = GripperState()
        g.width = float(2 * self.w.d.qpos[FINGER_QPOS].mean())
        g.max_width = 0.08
        g.is_grasped = self.grasped
        g.temperature = 30
        return g

    def stop(self):
        return True
