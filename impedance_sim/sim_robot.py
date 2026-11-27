"""MuJoCo backend: FR3 + Franka Hand (moving fingers) + Yash's gripper attachments,
duster and D435 mount + whiteboard.

The board comes from a calibration YAML (same format as the real calibrations),
so sim and real share one code path.

Tool parts and where they come from (see assets/README.md):
  * Franka Hand + fingers: MuJoCo Menagerie franka_emika_panda/hand.xml, black
    finger pads removed (Yash's attachments slide over the bare metal fingers)
  * gripper attachment on each finger, duster, D435 mount: Yash's STLs, placed
    as in his URDF; the D435 itself is a 90 x 25 x 25 mm box
  * the duster is held in the attachments' V with the handle end against the
    lip. In the sim it is fixed to the hand (a firm grasp); the fingers close to
    GRIP_WIDTH but do not hold it by friction.
  * contact with the board: a thin cylinder of diameter PAD_CONTACT_WIDTH under
    the duster (the cloth's effective contact patch, tunable), not the mesh.
"""
import mujoco
import numpy as np

import config as C
from board import Board
from robot_interface import RobotInterface, RobotState

# Franka Hand on the flange: rotated -45 deg about z, 0.107 m out (as in Franka's URDF).
_HAND_QUAT = [np.cos(-np.pi / 8), 0, 0, np.sin(-np.pi / 8)]
_FINGER_MAX = 0.04                       # m per finger (Franka Hand: 80 mm total)
_VISUAL = dict(contype=0, conaffinity=0, group=2)
FINGER_QPOS = slice(7, 9)                # the two finger joints come right after the arm
GRIPPER_CTRL = 7                         # Menagerie's hand actuator (0..255 -> 0..40 mm per finger)


def _quat_z(angle):
    return [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]


def _add_franka_hand(spec, link7):
    hand_xml = C.FRANKA_HAND_DIR / "hand.xml"
    if not hand_xml.exists():
        raise FileNotFoundError(f"Franka Hand model not found at {hand_xml}. See README "
                                "'Setup' or set FRANKA_HAND_DIR.")
    hs = mujoco.MjSpec.from_file(str(hand_xml))
    for mesh in hs.meshes:                                  # absolute paths: specs merge
        mesh.file = str(C.FRANKA_HAND_DIR / "assets" / mesh.file)
    for g in list(hs.geoms):                                # take the black pads off
        if g.meshname == "finger_1" or g.classname.name.startswith("fingertip_pad"):
            hs.delete(g)
    hand = hs.body("hand")
    hand.quat = [1, 0, 0, 0]
    frame = link7.add_frame(pos=[0, 0, 0.107], quat=_HAND_QUAT)
    frame.attach_body(hand, "hand_", "")       # prefix: material names clash with fr3.xml
    for name in ("hand", "left_finger", "right_finger"):
        spec.body(f"hand_{name}").name = name
    for ex in spec.excludes:                    # the hand's own exclude pairs use the names
        ex.bodyname1, ex.bodyname2 = (n.removeprefix("hand_") for n in (ex.bodyname1, ex.bodyname2))
    return spec.body("hand")


def build_model(board: Board, tool: str = "duster") -> mujoco.MjModel:
    """tool: "duster" (wiping) or "pen" (drawing); either is held fixed in the hand."""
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
    world.add_light(pos=[1.5, 0.5, 1.0], dir=[-1, -0.3, -0.6], diffuse=[0.4] * 3)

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

    # --- Franka Hand with fingers, black pads off
    hand = _add_franka_hand(spec, spec.body("fr3_link7"))
    hand.add_site(name="hand_tcp", pos=[0, 0, C.HAND_TCP_FROM_FLANGE], size=[0.004, 0, 0])

    mm = [0.001] * 3
    spec.add_mesh(name="attachment", file=str(C.ASSETS / "gripper_attachment.stl"), scale=mm)
    spec.add_mesh(name="duster", file=str(C.ASSETS / "duster.stl"), scale=mm)
    spec.add_mesh(name="camera_mount", file=str(C.ASSETS / "d435_camera_mount.stl"), scale=mm)

    # --- Yash's attachment on each finger (his URDF: xyz 0 0.07866 -0.010, rpy 0 0 -pi/2)
    for side in ("left", "right"):
        finger = spec.body(f"{side}_finger")
        finger.add_geom(name=f"{side}_attachment", type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname="attachment", pos=[0, 0.07866, -0.010], quat=_quat_z(-np.pi / 2),
                        rgba=[0.95, 0.45, 0.1, 1], **_VISUAL)
        # his collision box (outer part of the attachment), so it can't pass through the board
        finger.add_geom(name=f"{side}_attachment_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[0, 0.07866 - 0.0684, 0.046], size=[0.0135, 0.0075, 0.015],
                        group=3, rgba=[1, 0, 0, 0.3])

    # --- D435 + Franka's printed mount (his URDF, camera_side = +1)
    if C.CAMERA_ON_HAND:
        cam = hand.add_body(name="camera", pos=list(C.CAMERA_COM_HAND))
        cam.add_geom(name="camera_mount", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="camera_mount",
                     pos=np.array([0.063, 0.030, 0]) - C.CAMERA_COM_HAND, quat=_quat_z(np.pi),
                     rgba=[0.15, 0.15, 0.15, 1], mass=0, **_VISUAL)
        cam.add_geom(name="d435", type=mujoco.mjtGeom.mjGEOM_BOX,
                     pos=np.array([0.050, 0, 0.0525]) - C.CAMERA_COM_HAND,
                     size=[0.0125, 0.045, 0.0125], rgba=[0.55, 0.57, 0.6, 1], mass=0, **_VISUAL)
        cam.add_geom(name="d435_glass", type=mujoco.mjtGeom.mjGEOM_BOX,
                     pos=np.array([0.050, 0, 0.0652]) - C.CAMERA_COM_HAND,
                     size=[0.009, 0.040, 0.0003], rgba=[0.05, 0.05, 0.08, 1], mass=0, **_VISUAL)
        cam.add_geom(name="camera_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005],
                     mass=C.CAMERA_MASS, contype=0, conaffinity=0, group=4)

    # The tool is fixed to the hand (= firm grasp). Either way the contact geom is "pad"
    # and the controlled point is the "tcp" site, so the controller and loop don't change.
    contact = dict(friction=[0.3, 0.005, 0.0001], solref=[0.02, 1.5], priority=1)
    if tool == "duster":
        # handle end against the attachments' lip
        body = hand.add_body(name="duster", pos=[0, 0, C.DUSTER_HANDLE_END_FROM_FLANGE])
        body.add_geom(name="duster_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="duster",
                      rgba=[0.35, 0.35, 0.42, 1], mass=C.DUSTER_MASS, **_VISUAL)
        body.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      pos=[0, 0, C.DUSTER_LENGTH - 0.004], size=[C.PAD_CONTACT_WIDTH / 2, 0.004],
                      rgba=[0.1, 0.4, 0.9, 0.6], mass=0, group=3, **contact)
        body.add_site(name="tcp", pos=[0, 0, C.DUSTER_LENGTH], size=[0.004, 0, 0])
        # (flat cylinder on the board gets several contact points: MuJoCo's multi-CCD is on by default)
    elif tool == "pen":
        # hexagonal face against the attachments' lip, tip away from the hand (STL flipped about x)
        body = hand.add_body(name="pen", pos=[0, 0, C.PEN_CAP_END_FROM_FLANGE])
        spec.add_mesh(name="pen", file=str(C.ASSETS / "pen_with_attachment.stl"), scale=mm)
        body.add_geom(name="pen_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pen",
                      pos=[0, 0, C.PEN_CAP_TOP_IN_STL], quat=[0, 1, 0, 0],
                      rgba=[0.1, 0.3, 0.9, 1], mass=C.PEN_MASS, **_VISUAL)
        body.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_SPHERE,       # rounded tip
                      pos=[0, 0, C.PEN_LENGTH - C.PEN_TIP_RADIUS], size=[C.PEN_TIP_RADIUS, 0, 0],
                      rgba=[0.1, 0.4, 0.9, 0.6], mass=0, group=3, **contact)
        body.add_site(name="tcp", pos=[0, 0, C.PEN_LENGTH], size=[0.004, 0, 0])
    else:
        raise ValueError(f"tool must be 'duster' or 'pen', not {tool!r}")
    for side in ("left", "right"):                        # the grasp is modelled as rigid
        spec.add_exclude(bodyname1=f"{side}_finger", bodyname2=tool)
    return spec.compile()


def width_to_ctrl(width):
    """Franka gripper width (both fingers) -> Menagerie hand actuator command."""
    return np.clip(width / 2 / _FINGER_MAX, 0, 1) * 255


def grip_width_for(tool):
    """Closed gripper width on the tool (m)."""
    return C.PEN_GRIP_WIDTH if tool == "pen" else C.GRIP_WIDTH


def init_data(model, data, q_arm, grip_width=C.GRIP_WIDTH):
    """Arm at q_arm, fingers closed on the tool (default: the duster handle)."""
    data.qpos[:7] = q_arm
    data.qpos[FINGER_QPOS] = grip_width / 2
    data.ctrl[GRIPPER_CTRL] = width_to_ctrl(grip_width)
    mujoco.mj_forward(model, data)


class MuJoCoRobot(RobotInterface):
    def __init__(self, board: Board, q0=C.Q_START, tool="duster"):
        self.board = board
        self.tool = tool
        self.model = build_model(board, tool)
        self.data = mujoco.MjData(self.model)
        init_data(self.model, self.data, q0, grip_width_for(tool))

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

    def gripper_width(self) -> float:
        return float(2 * self.data.qpos[FINGER_QPOS].mean())

    def set_gripper(self, width) -> None:
        """Command the finger width (m, both fingers); they move over the next steps."""
        self.data.ctrl[GRIPPER_CTRL] = width_to_ctrl(width)

    def board_contact_force(self) -> float:
        """Normal force between pad and board (N), raw (flickers every 1 ms)."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if {c.geom1, c.geom2} == {self._pad, self._board}:
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                total += f6[0]
        return total
