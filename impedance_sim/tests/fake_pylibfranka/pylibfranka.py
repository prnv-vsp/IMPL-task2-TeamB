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
Set FAKE_FRANKA_VIEW=1 to watch it in the MuJoCo viewer, FAKE_FRANKA_TOOL=pen for the pen,
FAKE_FRANKA_INK=<text> to write that text on the board (for the wrist camera), or
FAKE_FRANKA_INK=img:<path>[@<size m>] to draw a picture's edges as pen lines,
FAKE_FRANKA_ERASE_P=0.75 for a pad that wipes only 75 % of the ink under it per pass (FAKE_FRANKA_SEED),
FAKE_FRANKA_RECORD=<video.webm> to record the run (sim_recorder.py).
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
from sim_robot import FINGER_QPOS, TOOL_GRIP, build_model, grip_width_for, init_data, width_to_ctrl   # noqa: E402

FAKE = True
# Pad ~20 cm above the middle of the sim board, tool pointing down.
Q_ABOVE_BOARD = [-0.3963, 0.0976, -0.4581, -2.2466, 0.056, 2.337, -0.1046]
ERASE_MIN_FORCE = 2.0    # N: with FAKE_FRANKA_INK, the duster pad pressing harder than this wipes ink off
PEN_MIN_FORCE = 0.5      # N: the pen tip pressing harder than this leaves ink
SEAT_TIME = 0.5          # s: the V pulls a grasped tool onto the hand axis while the fingers close
GRASP_CENTRE_TOL = 0.005  # m: the V centres a tool this far off the hand axis (station)
GRASP_DEPTH = 0.008       # m: and lifts it onto the lip from this far below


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
        tool = os.environ.get("FAKE_FRANKA_TOOL", "duster")          # or "pen", or "station" (empty hand)
        self.m = build_model(board, tool)
        self.d = mujoco.MjData(self.m)
        # Start like a user would leave it: guided by hand to ~20 cm above the board.
        q0 = os.environ.get("FAKE_FRANKA_Q")
        init_data(self.m, self.d, [float(v) for v in q0.split(",")] if q0 else Q_ABOVE_BOARD,
                  grip_width_for(tool))
        self.board, self.tool = board, tool
        self.hand_tcp = self.m.site("hand_tcp").id
        self.hand = self.m.body("hand").id
        self.board_geom = self.m.geom("board").id
        # robot side of a contact (what the FR3's force estimate sees): the arm + hand, and a held tool
        link0 = self.m.body("fr3_link0").id
        self.robot_body = (self.m.body_rootid == link0) & (np.arange(self.m.nbody) != link0)
        self.station = tool == "station"
        self.tools = {t: self.m.body(t).id for t in ("pen", "duster")} if self.station else {}
        self.held, self.pad = None, None
        if not self.station:
            self.held, self.pad = tool, self.m.geom("pad").id
            self.robot_body[self.m.body(tool).id] = True
        self.NE_T_EE = np.eye(4)
        self.ink = None
        if os.environ.get("FAKE_FRANKA_INK") or tool in ("pen", "station"):   # ink layer (sim_camera)
            from sim_camera import BoardInk
            self.ink = BoardInk(self.m, board)
            spec = os.environ.get("FAKE_FRANKA_INK", "")
            if spec.startswith("img:"):                       # img:<path>[@<size m>]: a picture's edges
                path, _, size = spec[4:].partition("@")
                self.ink.draw_image(path, float(size) if size else 0.30)
            elif spec:
                self.ink.draw_text(spec)
            self.ink.sync()                                   # before any viewer / camera renders
        self.wrist_cam = None                                 # one renderer per process (sim_camera)
        # FAKE_FRANKA_ERASE_P: chance that one pass of the pressing pad wipes the ink under it (default 1)
        self.erase_p = float(os.environ.get("FAKE_FRANKA_ERASE_P", "1"))
        self.rng = np.random.default_rng(int(os.environ["FAKE_FRANKA_SEED"]) if os.environ.get("FAKE_FRANKA_SEED") else None)
        self.stays = None
        self.recorder = None
        if os.environ.get("FAKE_FRANKA_RECORD"):              # video of the run (sim_recorder.py)
            import atexit
            from sim_recorder import Recorder
            self.recorder = Recorder(self, os.environ["FAKE_FRANKA_RECORD"])
            atexit.register(self.recorder.close)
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
        s.O_F_ext_hat_K = self.ext_wrench()
        s.control_command_success_rate = 1.0
        s.time = self.d.time
        s._world_time = self.d.time
        return s

    def ext_wrench(self):
        """Contact wrench of the world on the robot and the tool it holds, base frame: force (N) and
        torque about the end-effector point (Nm), as O_F_ext_hat_K on the real FR3 (here exact)."""
        F, M, f6 = np.zeros(3), np.zeros(3), np.zeros(6)
        p_ee = self.ee()[:3, 3]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            r1, r2 = self.robot_body[self.m.geom_bodyid[c.geom1]], self.robot_body[self.m.geom_bodyid[c.geom2]]
            if r1 != r2:
                mujoco.mj_contactForce(self.m, self.d, i, f6)
                f = c.frame.reshape(3, 3).T @ f6[:3]          # on geom2, along the normal geom1 -> geom2
                f = f if r2 else -f
                F += f
                M += np.cross(c.pos - p_ee, f)
        return np.concatenate([F, M])

    def ext_force(self):
        return self.ext_wrench()[:3]

    # --- station: grasping a free tool = switching its weld to the hand on --------------------
    def tool_between_fingers(self):
        """The tool whose top face is centred between the open fingers and at the lip (or None)."""
        Rh, xh = self.d.xmat[self.hand].reshape(3, 3), self.d.xpos[self.hand]
        for t, b in self.tools.items():
            p = Rh.T @ (self.d.xpos[b] - xh)
            axis = Rh[:, 2] @ self.d.xmat[b].reshape(3, 3)[:, 2]
            if np.hypot(p[0], p[1]) < GRASP_CENTRE_TOL and -0.002 < p[2] - C.PEN_CAP_END_FROM_FLANGE < GRASP_DEPTH \
                    and axis > np.cos(np.radians(10)):
                return t
        return None

    def attach(self, t):
        """Weld tool t to the hand. The V of the fingers pulls it onto the hand axis and the lip seats it
        while the gripper closes: the weld starts at the tool's pose now and moves to the seated pose
        (on the lip, in line with the hand, its yaw kept) over SEAT_TIME, while the arm runs."""
        b, e = self.tools[t], self.m.equality(f"grasp_{t}").id
        Rh, xh = self.d.xmat[self.hand].reshape(3, 3), self.d.xpos[self.hand]
        Rrel = Rh.T @ self.d.xmat[b].reshape(3, 3)
        q0 = np.zeros(4)
        mujoco.mju_mat2Quat(q0, Rrel.flatten())
        yaw = np.arctan2(Rrel[1, 0], Rrel[0, 0])
        self.seat = (self.d.time, Rh.T @ (self.d.xpos[b] - xh), q0,
                     np.array([0.0, 0.0, C.PEN_CAP_END_FROM_FLANGE]),          # top face on the lip
                     np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), e)   # in line with the hand
        self.m.eq_data[e, :3] = 0.0                                      # anchor: the tool's origin
        self.m.eq_data[e, 10] = 1.0
        self._seat_step()
        self.d.eq_active[e] = 1
        self.held, self.pad = t, self.m.geom(f"{t}_pad").id
        self.robot_body[b] = True

    def _seat_step(self):
        t0, p0, q0, p1, q1, e = self.seat
        s = min((self.d.time - t0) / SEAT_TIME, 1.0)
        s = s * s * (3 - 2 * s)                                          # smooth
        q = (1 - s) * q0 + s * (q1 if q0 @ q1 >= 0 else -q1)
        self.m.eq_data[e, 3:6] = (1 - s) * p0 + s * p1
        self.m.eq_data[e, 6:10] = q / np.linalg.norm(q)
        if s >= 1.0:
            self.seat = None

    def release(self):
        self.seat = None
        if self.station and self.held is not None:
            self.d.eq_active[self.m.equality(f"grasp_{self.held}").id] = 0
            self.robot_body[self.tools[self.held]] = False
            self.held, self.pad = None, None

    def pad_force(self):
        """Normal force between the held tool's contact geom and the board (N)."""
        if self.pad is None:
            return 0.0
        f, f6 = 0.0, np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if {c.geom1, c.geom2} == {self.pad, self.board_geom}:
                mujoco.mj_contactForce(self.m, self.d, i, f6)
                f += f6[0]
        return f

    def step(self, tau):
        if self.station and getattr(self, 'seat', None) is not None:
            self._seat_step()
        gravity = self._gravity()
        self.d.ctrl[:7] = np.clip(tau + gravity, -C.TAU_MAX, C.TAU_MAX)   # robot adds gravity
        mujoco.mj_step(self.m, self.d)
        tick = int(round(self.d.time * 1000))
        if self.ink is not None and self.held == "duster" and tick % 5 == 0:
            if self.pad_force() > ERASE_MIN_FORCE:                     # the pad wipes ink off
                if self.stays is None and self.erase_p < 1.0:          # a new pass: where it fails this time
                    self.stays = self.ink.smudge_field(self.erase_p, self.rng)
                self.ink.erase_disk(self.board.to_board(self.d.geom_xpos[self.pad])[:2], C.PAD_CONTACT_WIDTH / 2,
                                    self.stays)
            elif self.pad_force() < 0.5:                               # pad off the board: the pass is over
                self.stays = None
        if self.ink is not None and self.held == "pen" and tick % 2 == 0 \
                and self.pad_force() > PEN_MIN_FORCE:                 # the pen tip leaves ink
            self.ink.draw_dot(self.board.to_board(self.d.geom_xpos[self.pad])[:2])
        if self.recorder is not None:
            self.recorder.tick()
        if self.viewer is not None and self.ink is not None and tick % 100 == 0 and self.ink.changed:
            self.ink.sync()
            self.viewer.update_texture(self.ink.tex_id)
        if self.viewer is not None and tick % 16 == 0:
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
    """Fake franka::Gripper. Calls block until done, like the real one. With a tool fixed in the
    hand (FAKE_FRANKA_TOOL=duster/pen) it starts closed on it and the tool never leaves the hand.
    In the station (FAKE_FRANKA_TOOL=station) it starts open; grasp() takes the tool whose top is
    at the lip between the fingers (its weld goes on), move()/homing() to a wider width let go."""
    def __init__(self, ip):
        print(f"[FAKE pylibfranka] gripper at {ip}")
        self.w = _get_world()
        self.grasped = not self.w.station or self.w.held is not None   # the world says what is held

    def _set(self, width):
        self.w.d.qpos[FINGER_QPOS] = width / 2
        self.w.d.ctrl[7] = width_to_ctrl(width)
        mujoco.mj_forward(self.w.m, self.w.d)

    def _let_go(self, width):
        if self.w.station and self.w.held is not None and width > TOOL_GRIP[self.w.held] + 0.002:
            self.w.release()

    def homing(self):
        self._let_go(0.08)
        self._set(0.08)
        self.grasped = False
        return True

    def move(self, width, speed):
        assert 0 <= width <= 0.08 and speed > 0
        self._let_go(width)
        self._set(width)
        self.grasped = False
        return True

    def grasp(self, width, speed, force, epsilon_inner=0.005, epsilon_outer=0.005):
        assert speed > 0 and 0 < force <= 70
        if self.w.station:
            t = self.w.held or self.w.tool_between_fingers()
            if t is None:                           # nothing between the fingers: they close fully
                self._set(0.0)
                self.grasped = width - epsilon_inner <= 0.0
                return self.grasped
            self._set(TOOL_GRIP[t])
            self.grasped = width - epsilon_inner <= TOOL_GRIP[t] <= width + epsilon_outer
            if self.grasped:
                self.w.attach(t)
            else:                                   # wrong width: the real gripper lets go of the force
                self.w.release()
            return self.grasped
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
