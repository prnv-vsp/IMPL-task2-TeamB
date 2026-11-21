"""MuJoCo backend: FR3 + flange-mounted wiping tool + flat whiteboard."""
import mujoco
import numpy as np

import config as C
from robot_interface import RobotInterface, RobotState


def build_model() -> mujoco.MjModel:
    fr3_xml = C.FR3_MODEL_DIR / "fr3.xml"
    if not fr3_xml.exists():
        raise FileNotFoundError(
            f"FR3 model not found at {fr3_xml}. See README 'Setup' "
            "or set FR3_MODEL_DIR.")
    spec = mujoco.MjSpec.from_file(str(fr3_xml))
    spec.option.timestep = C.DT

    # Position actuators -> pure torque motors (ctrl = joint torque in Nm).
    for act, tmax in zip(spec.actuators, C.TAU_MAX):
        act.set_to_motor()
        act.ctrlrange = [-tmax, tmax]
        act.forcerange = [-tmax, tmax]

    world = spec.worldbody
    world.add_light(pos=[0.5, 0, 2.0], dir=[0, 0, -1])
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   size=[2, 2, 0.1], rgba=[0.6, 0.6, 0.62, 1])

    # Whiteboard: thin box, top surface at BOARD_TOP_Z.
    hx, hy = C.BOARD_SIZE / 2
    world.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[*C.BOARD_CENTER, C.BOARD_THICKNESS / 2],
                   size=[hx, hy, C.BOARD_THICKNESS / 2],
                   rgba=[0.97, 0.97, 0.97, 1], friction=[0.3, 0.005, 0.0001])

    # Tool on the flange (link7 attachment_site is at z=0.107 in link7).
    link7 = spec.body("fr3_link7")
    tool = link7.add_body(name="wiping_tool", pos=[0, 0, 0.107])
    shaft_len = C.TOOL_LENGTH - 0.01
    tool.add_geom(name="tool_shaft", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=[0, 0, shaft_len / 2], size=[0.02, shaft_len / 2],
                  rgba=[0.2, 0.2, 0.2, 1], mass=0.15, contype=0, conaffinity=0)
    tool.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[0, 0, C.TOOL_LENGTH - 0.005],
                  size=[C.PAD_HALF, C.PAD_HALF, 0.005],
                  rgba=[0.1, 0.4, 0.9, 1], mass=0.05,
                  friction=[0.3, 0.005, 0.0001],
                  solref=C.PAD_SOLREF, priority=1)   # pad's softness wins
    tool.add_site(name="tcp", pos=[0, 0, C.TOOL_LENGTH], size=[0.005, 0, 0])

    return spec.compile()


class MuJoCoRobot(RobotInterface):
    def __init__(self, q0=C.Q_START):
        self.model = build_model()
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
            q=d.qpos[:7].copy(),
            dq=d.qvel[:7].copy(),
            ee_pos=d.site_xpos[self._tcp].copy(),
            ee_rot=d.site_xmat[self._tcp].reshape(3, 3).copy(),
            jacobian=np.vstack([self._jp[:, :7], self._jr[:, :7]]),
            tau_comp=d.qfrc_bias[:7].copy(),   # gravity + Coriolis
        )

    def send_torque(self, tau: np.ndarray) -> None:
        self.data.ctrl[:7] = tau
        mujoco.mj_step(self.model, self.data)

    def time(self) -> float:
        return self.data.time

    # --- sim-only helper (the real robot gives O_F_ext_hat_K instead) -------
    def board_contact_force(self) -> float:
        """Normal force between pad and board (N)."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if {c.geom1, c.geom2} == {self._pad, self._board}:
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                total += f6[0]
        return total
