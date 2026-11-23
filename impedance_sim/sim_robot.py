"""MuJoCo backend: FR3 + Franka Hand (as a mass) + duster + whiteboard.

The board comes from a calibration YAML (same format as the real calibrations),
so sim and real share one code path.
"""
import mujoco
import numpy as np

import config as C
from board import Board
from robot_interface import RobotInterface, RobotState

# Franka Hand: NE frame = flange rotated -45 deg about z, then 0.1034 m along z.
_HAND_QUAT = [np.cos(-np.pi / 8), 0, 0, np.sin(-np.pi / 8)]


def build_model(board: Board) -> mujoco.MjModel:
    fr3_xml = C.FR3_MODEL_DIR / "fr3.xml"
    if not fr3_xml.exists():
        raise FileNotFoundError(f"FR3 model not found at {fr3_xml}. See README "
                                "'Setup' or set FR3_MODEL_DIR.")
    spec = mujoco.MjSpec.from_file(str(fr3_xml))
    spec.option.timestep = C.DT

    for act, tmax in zip(spec.actuators, C.TAU_MAX):      # torque motors
        act.set_to_motor()
        act.ctrlrange = [-tmax, tmax]
        act.forcerange = [-tmax, tmax]

    world = spec.worldbody
    world.add_light(pos=[0.4, -0.4, 2.0], dir=[0, 0, -1])

    # Board: box spanning the 4 corners + margin, top face = drawing plane.
    cu, cv = np.array([board.to_board(p)[:2] for p in board.corners]).T
    u0, u1, v0, v1 = cu.min() - 0.05, cu.max() + 0.05, cv.min() - 0.05, cv.max() + 0.05
    th = 0.01
    centre = board.to_base((u0 + u1) / 2, (v0 + v1) / 2, -th / 2)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, board.R.flatten())
    world.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, quat=quat,
                   size=[(u1 - u0) / 2, (v1 - v0) / 2, th / 2],
                   rgba=[0.97, 0.97, 0.97, 1], friction=[0.3, 0.005, 0.0001])
    for i, p in enumerate(board.corners):                 # marker positions (visual)
        world.add_geom(name=f"marker{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=board.to_base(*board.to_board(p)[:2], 0.0005), quat=quat,
                       size=[0.025, 0.025, 0.0005], rgba=[0.1, 0.1, 0.1, 1],
                       contype=0, conaffinity=0)
    low = min(board.to_base(u, v, -th)[2] for u in (u0, u1) for v in (v0, v1))
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, low - 0.001],
                   size=[2, 2, 0.1], rgba=[0.6, 0.6, 0.62, 1])

    # Hand (one solid block standing in for the Franka Hand) on the flange.
    link7 = spec.body("fr3_link7")
    hand = link7.add_body(name="hand", pos=[0, 0, 0.107], quat=_HAND_QUAT)
    hand.add_geom(name="hand_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.04],
                  size=[0.03, 0.10, 0.03], rgba=[0.9, 0.9, 0.9, 1], mass=C.HAND_MASS,
                  contype=0, conaffinity=0)
    hand.add_site(name="hand_tcp", pos=[0, 0, C.HAND_TCP_FROM_FLANGE], size=[0.004, 0, 0])

    # Duster held between the fingers. Contact box = EFFECTIVE contact area.
    L = C.HAND_TCP_FROM_FLANGE + C.DUSTER_PAD_BELOW_TCP
    hand.add_geom(name="duster_handle", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[0, 0, L - 0.020], size=[0.0135, 0.0135, 0.012],
                  rgba=[0.35, 0.35, 0.4, 1], mass=C.DUSTER_MASS, contype=0, conaffinity=0)
    hand.add_geom(name="duster_pad_visual", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[0, 0, L - 0.004], size=[C.PAD_HALF, C.PAD_HALF, 0.004],
                  rgba=[0.1, 0.4, 0.9, 0.5], mass=0.001, contype=0, conaffinity=0)
    w = C.PAD_CONTACT_WIDTH / 2
    hand.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, L - 0.004],
                  size=[w, w, 0.004], rgba=[0.1, 0.4, 0.9, 1], mass=0.001,
                  friction=[0.3, 0.005, 0.0001], solref=[0.02, 1.5], priority=1)
    hand.add_site(name="tcp", pos=[0, 0, L], size=[0.004, 0, 0])
    return spec.compile()


class MuJoCoRobot(RobotInterface):
    def __init__(self, board: Board, q0=C.Q_START):
        self.board = board
        self.model = build_model(board)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:7] = q0
        mujoco.mj_forward(self.model, self.data)

        self._tcp = self.model.site("tcp").id
        self._pad = self.model.geom("pad").id
        self._board = self.model.geom("board").id
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))

    def read_state(self) -> RobotState:
        m, d = self.model, self.data
        mujoco.mj_jacSite(m, d, self._jp, self._jr, self._tcp)
        return RobotState(
            q=d.qpos[:7].copy(), dq=d.qvel[:7].copy(),
            ee_pos=d.site_xpos[self._tcp].copy(),
            ee_rot=d.site_xmat[self._tcp].reshape(3, 3).copy(),
            jacobian=np.vstack([self._jp[:, :7], self._jr[:, :7]]),
            tau_comp=d.qfrc_bias[:7].copy(),               # gravity + Coriolis
            f_ext=self.board.normal * self.board_contact_force(),
        )

    def send_torque(self, tau: np.ndarray) -> None:
        self.data.ctrl[:7] = tau
        mujoco.mj_step(self.model, self.data)

    def time(self) -> float:
        return self.data.time

    def board_contact_force(self) -> float:
        """Normal force between pad and board (N), raw (flickers every 1 ms)."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if {c.geom1, c.geom2} == {self._pad, self._board}:
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                total += f6[0]
        return total
