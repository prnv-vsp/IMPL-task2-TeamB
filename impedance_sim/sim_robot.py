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

Ink (Zhenghao, f948190): with OpenCV the board is textured and MuJoCoRobot.ink is its ink layer
(sim_camera.BoardInk, None without OpenCV); the held pad wipes the ink under it.
"""
import time

import mujoco
import numpy as np

import config as C
from board import Board
from robot_interface import RobotInterface, RobotState

# Franka Hand on the flange: rotated -45 deg about z, 0.107 m out (as in Franka's URDF).
_HAND_QUAT = [np.cos(-np.pi / 8), 0, 0, np.sin(-np.pi / 8)]
_FINGER_MAX = 0.04                       # m per finger (Franka Hand: 80 mm total)
_VISUAL = dict(contype=0, conaffinity=0, group=2)
# The D435 box is in its own group: the viewer shows it, the wrist camera inside it does not.
D435_GROUP = 1
D435_BODY = dict(contype=0, conaffinity=0, group=D435_GROUP)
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
    """tool: "duster" (wiping) or "pen" (drawing), held fixed in the hand; or "station": the hand
    is empty and both tools stand beside the base, to be picked up (fake Gripper.grasp)."""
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
    u0, u1, v0, v1 = board_extent(board)
    th = 0.01
    centre = board.to_base((u0 + u1) / 2, (v0 + v1) / 2, -th / 2)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, board.R.flatten())
    world.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, quat=quat,
                   size=[(u1 - u0) / 2, (v1 - v0) / 2, th / 2],
                   rgba=[0.97, 0.97, 0.97, 1], friction=[0.3, 0.005, 0.0001])
    try:                                                  # printed surface: real ArUco markers + ink layer
        _add_board_surface(spec, board, quat, (u0, u1, v0, v1))
    except ImportError:                                   # no OpenCV: plain marker squares
        for i, p in enumerate(board.corners):
            world.add_geom(name=f"marker{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=board.to_base(*board.to_board(p)[:2], 0.0005), quat=quat,
                           size=[C.ARUCO_SIZE / 2, C.ARUCO_SIZE / 2, 0.0005], rgba=[0.1, 0.1, 0.1, 1],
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
                     size=[0.0125, 0.045, 0.0125], rgba=[0.55, 0.57, 0.6, 1], mass=0, **D435_BODY)
        cam.add_geom(name="d435_glass", type=mujoco.mjtGeom.mjGEOM_BOX,
                     pos=np.array([0.050, 0, 0.0652]) - C.CAMERA_COM_HAND,
                     size=[0.009, 0.040, 0.0003], rgba=[0.05, 0.05, 0.08, 1], mass=0, **D435_BODY)
        cam.add_geom(name="camera_mass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005],
                     mass=C.CAMERA_MASS, contype=0, conaffinity=0, group=4)
        # Its colour camera (sim_camera.py). MuJoCo cameras look along their -z with y up:
        # camera x = hand +y (image right), camera y = hand +x (image up), camera z = hand -z.
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float).flatten())
        hand.add_camera(name="wrist_cam", pos=list(C.CAM_POS_IN_HAND), quat=q, fovy=C.CAM_FOVY_DEG)
        spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, C.CAM_RES[0])
        spec.visual.global_.offheight = max(spec.visual.global_.offheight, C.CAM_RES[1])

    if tool in ("duster", "pen"):
        # The tool is fixed to the hand (= firm grasp). Either way the contact geom is "pad"
        # and the controlled point is the "tcp" site, so the controller and loop don't change.
        _add_tool(spec, hand.add_body(name=tool, pos=[0, 0, C.PEN_CAP_END_FROM_FLANGE]), tool, "")
        for side in ("left", "right"):                    # the grasp is modelled as rigid
            spec.add_exclude(bodyname1=f"{side}_finger", bodyname2=tool)
    elif tool == "station":
        _add_station(spec, low - 0.001)                  # on the table plane
    else:
        raise ValueError(f"tool must be 'duster', 'pen' or 'station', not {tool!r}")
    return spec.compile()


TOOL_GRIP = {"pen": C.PEN_GRIP_WIDTH, "duster": C.GRIP_WIDTH}
TOOL_MARKER = {"pen": (C.PEN_MARKER_ID, C.PEN_MARKER_SIZE), "duster": (C.DUSTER_MARKER_ID, C.DUSTER_MARKER_SIZE)}
_CONTACT = dict(friction=[0.3, 0.005, 0.0001], solref=[0.02, 1.5], priority=1)
# A free tool (station) held by the grasp weld: MuJoCo scales a contact's softness with the mass of the
# body it is on (30 g here, the whole arm when the tool is part of the hand), and the pad sank through
# the board at 5 N. Absolute stiffness / damping instead (negative solref): 0.5 mm at 10 N.
_CONTACT_FREE = dict(_CONTACT, solref=[-20000.0, -200.0])


def _add_tool(spec, body, tool, prefix, contact=_CONTACT):
    """Tool geoms on `body`, whose origin is the tool's top face (the lip datum) and whose z axis
    runs down the tool (= hand z when held). Names: <prefix>pad (contact), <prefix>tcp (site)."""
    mm = [0.001] * 3
    if tool == "duster":
        body.add_geom(name="duster_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="duster",
                      rgba=[0.35, 0.35, 0.42, 1], mass=C.DUSTER_MASS, **_VISUAL)
        body.add_geom(name=f"{prefix}pad", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      pos=[0, 0, C.DUSTER_LENGTH - 0.004], size=[C.PAD_CONTACT_WIDTH / 2, 0.004],
                      rgba=[0.1, 0.4, 0.9, 0.6], mass=0, group=3, **contact)
        body.add_site(name=f"{prefix}tcp", pos=[0, 0, C.DUSTER_LENGTH], size=[0.004, 0, 0])
        # (flat cylinder on the board gets several contact points: MuJoCo's multi-CCD is on by default)
    else:
        # hexagonal face against the attachments' lip, tip away from the hand (STL flipped about x)
        if spec.mesh("pen") is None:
            spec.add_mesh(name="pen", file=str(C.ASSETS / "pen_with_attachment.stl"), scale=mm)
        body.add_geom(name="pen_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pen",
                      pos=[0, 0, C.PEN_CAP_TOP_IN_STL], quat=[0, 1, 0, 0],
                      rgba=[0.1, 0.3, 0.9, 1], mass=C.PEN_MASS, **_VISUAL)
        body.add_geom(name=f"{prefix}pad", type=mujoco.mjtGeom.mjGEOM_SPHERE,       # rounded tip
                      pos=[0, 0, C.PEN_LENGTH - C.PEN_TIP_RADIUS], size=[C.PEN_TIP_RADIUS, 0, 0],
                      rgba=[0.1, 0.4, 0.9, 0.6], mass=0, group=3, **contact)
        body.add_site(name=f"{prefix}tcp", pos=[0, 0, C.PEN_LENGTH], size=[0.004, 0, 0])


def _marker_texture(spec, name, marker_id):
    """ArUco marker with a 1-cell white border, as a texture + material."""
    import cv2
    cell = 24
    img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, 6 * cell)
    img = cv2.copyMakeBorder(img, cell, cell, cell, cell, cv2.BORDER_CONSTANT, value=255)
    img = np.repeat(img[:, :, None], 3, axis=2)
    spec.add_texture(name=f"{name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.shape[1],
                     height=img.shape[0], nchannel=3).data = img.tobytes()
    mat = spec.add_material(name=f"{name}_mat", specular=0.0, shininess=0.0, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_tex"


def _add_top_marker(spec, body, tool):
    """The tool's ArUco marker on its top face (body z = down the tool, so the face looks along -z)."""
    mid, size = TOOL_MARKER[tool]
    _marker_texture(spec, f"{tool}_marker", mid)
    a, z = size * 8 / 6 / 2, -0.0002                      # black square + white border, just above the face
    # quad seen from -z (above the tool): texture u along body x, v along body -y
    spec.add_mesh(name=f"{tool}_marker", uservert=[-a, a, z, a, a, z, a, -a, z, -a, -a, z],
                  userface=[0, 1, 2, 0, 2, 3], usertexcoord=[0, 1, 1, 1, 1, 0, 0, 0]
                  ).inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    body.add_geom(name=f"{tool}_marker", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{tool}_marker",
                  material=f"{tool}_marker_mat", mass=0, contype=0, conaffinity=0, group=2)


def _add_station(spec, table_z):
    """Tools beside the base, free (they move only when grasped): the pen tip-down in its stand,
    the duster pad-down. A weld per tool (off) holds it in the hand once the gripper closes on it
    (fake Gripper.grasp switches it on with the tool seated on the lip, as the V + lip do)."""
    world = spec.worldbody
    down = [0, 1, 0, 0]                                   # tool z (down the tool) = world -z
    wood = dict(rgba=[0.72, 0.55, 0.35, 1], friction=[0.5, 0.005, 0.0001])
    # pen stand: floor + 4 walls around a square hole
    (x, y), h, f, top = C.PEN_STAND_XY, C.STAND_HOLE, C.STAND_FLOOR, C.STAND_HEIGHT
    stand = world.add_body(name="pen_stand", pos=[x, y, table_z])
    w = 0.015                                             # wall thickness
    stand.add_geom(name="stand_floor", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, f / 2],
                   size=[h + w, h + w, f / 2], **wood)
    fun = C.STAND_FUNNEL                                  # 45 deg funnel at the top of the hole
    for i, (dx, dy, sx, sy) in enumerate(((h + w / 2, 0, w / 2, h + w), (-h - w / 2, 0, w / 2, h + w),
                                          (0, h + w / 2, h, w / 2), (0, -h - w / 2, h, w / 2))):
        stand.add_geom(name=f"stand_wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[dx, dy, (f + top - fun) / 2],
                       size=[sx, sy, (top - fun - f) / 2], **wood)
    th = 0.0015                                           # funnel plate half thickness
    c = np.array([h + fun / 2, 0, top - fun / 2]) - np.array([-1, 0, 1]) / np.sqrt(2) * th
    for k in range(4):                                    # the +x plate turned about z
        a = k * np.pi / 2
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        ex, ez = Rz @ np.array([1, 0, 1]) / np.sqrt(2), Rz @ np.array([-1, 0, 1]) / np.sqrt(2)   # slope, normal
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.column_stack([ex, np.cross(ez, ex), ez]).flatten())
        stand.add_geom(name=f"stand_funnel{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=Rz @ c, quat=q,
                       size=[fun / np.sqrt(2) / 2, h + fun, th], **wood)

    for tool, (tx, ty), z_top in (("pen", C.PEN_STAND_XY, table_z + f + C.PEN_LENGTH),
                                  ("duster", C.DUSTER_XY, table_z + C.DUSTER_LENGTH)):
        body = world.add_body(name=tool, pos=[tx, ty, z_top + 0.0005], quat=down)
        body.add_freejoint(name=f"{tool}_free")
        _add_tool(spec, body, tool, f"{tool}_", _CONTACT_FREE)
        _add_top_marker(spec, body, tool)
        if tool == "pen":                                 # barrel and cap: the stand holds the pen upright
            r = C.PEN_BARREL_RADIUS                       # capsule: its round end stands in for the taper
            body.add_geom(name="pen_barrel", type=mujoco.mjtGeom.mjGEOM_CAPSULE, mass=0, group=3,
                          fromto=[0, 0, C.PEN_CAP_LENGTH + r, 0, 0, C.PEN_LENGTH - 0.02], size=[r, 0, 0], **_CONTACT_FREE)
        # The V on each finger + the counterpart: 4 lines of contact on the round cap/handle, the tool
        # can neither move nor tilt in the hand. A weld's softness scales with the body's mass and
        # inertia (tiny for a 20 g pen): the default let 5 N at the pen tip tilt it 57 deg. Near-hard
        # (solimp 0.995-0.9999): 0.09 deg.
        spec.add_equality(name=f"grasp_{tool}", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          name1="hand", name2=tool, active=False, solref=[0.002, 1.0],
                          solimp=[0.995, 0.9999, 0.001, 0.5, 2.0])
        for side in ("left", "right"):                    # the grasp is the weld, not finger contact
            spec.add_exclude(bodyname1=f"{side}_finger", bodyname2=tool)


def width_to_ctrl(width):
    """Franka gripper width (both fingers) -> Menagerie hand actuator command."""
    return np.clip(width / 2 / _FINGER_MAX, 0, 1) * 255


def board_extent(board: Board):
    """(u0, u1, v0, v1): the board box in the drawing frame, the 4 corners + 5 cm margin."""
    cu, cv = np.array([board.to_board(p)[:2] for p in board.corners]).T
    return cu.min() - 0.05, cu.max() + 0.05, cv.min() - 0.05, cv.max() + 0.05


def _add_board_surface(spec, board: Board, quat, extent):
    """Thin textured quad on the board's top face (visual only; the box does the contact):
    white with the 4 ArUco markers (DICT_4X4_50, id i at corner i). The texture is also the
    ink layer (sim_camera.BoardInk). Texture row 0 = largest v, column 0 = smallest u.
    From Zhenghao's branch (f948190). Needs OpenCV."""
    import cv2
    u0, u1, v0, v1 = extent
    ppm = C.BOARD_TEX_PX_PER_MM * 1000.0                  # px per metre
    img = np.full((round((v1 - v0) * ppm), round((u1 - u0) * ppm), 3), 245, np.uint8)
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = round(C.ARUCO_SIZE * ppm)
    for i, p in enumerate(board.corners):
        u, v = board.to_board(p)[:2]
        col, row = round((u - u0) * ppm) - side // 2, round((v1 - v) * ppm) - side // 2
        img[row:row + side, col:col + side] = cv2.aruco.generateImageMarker(aruco, i, side)[:, :, None]
    h, w = img.shape[:2]
    spec.add_texture(name="board_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     width=w, height=h, nchannel=3).data = img.tobytes()
    mat = spec.add_material(name="board_mat", specular=0.0, shininess=0.0, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "board_tex"
    z = 0.0003                                            # just above the top face, no z-fighting
    mesh = spec.add_mesh(name="board_surface", uservert=[u0, v0, z, u1, v0, z, u1, v1, z, u0, v1, z],
                         userface=[0, 1, 2, 0, 2, 3], usertexcoord=[0, 1, 1, 1, 1, 0, 0, 0])
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(name="board_surface", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="board_surface",
                            material="board_mat", pos=board.origin, quat=quat, contype=0, conaffinity=0)


def viewer_tick(robot, viewer):
    """on_tick for control_loop.run with a passive viewer: real-time pacing, ink texture updates.
    Usable for several run() calls in a row (each restarts at i = 1, t = 0)."""
    state = {"t_wall0": 0.0}

    def on_tick(i):
        if not viewer.is_running():
            return False
        if i == 1:
            state["t_wall0"] = time.perf_counter()
        if i % 100 == 0 and robot.ink is not None and robot.ink.changed:
            robot.ink.sync()
            viewer.update_texture(robot.ink.tex_id)
        if i % 16 == 0:
            viewer.sync()
            lag = robot.time() - (time.perf_counter() - state["t_wall0"])
            if lag > 0:
                time.sleep(lag)
    return on_tick


def grip_width_for(tool):
    """Closed gripper width on the tool (m); open for the empty hand of the station."""
    return {"pen": C.PEN_GRIP_WIDTH, "station": C.OPEN_WIDTH}.get(tool, C.GRIP_WIDTH)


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
        self._t0 = 0.0
        self._tick = 0

        # Ink layer on the board texture (only with the textured board, i.e. OpenCV installed)
        self.ink = None
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "board_tex") >= 0:
            from sim_camera import BoardInk                      # (sim_camera imports this module)
            self.ink = BoardInk(self.model, board)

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
        self._tick += 1
        if self.ink is not None and self._tick % C.ERASE_EVERY == 0:
            self._wipe_ink()

    def start(self) -> None:
        self._t0 = self.data.time                         # each run() starts its plan at t = 0

    def time(self) -> float:
        return self.data.time - self._t0

    # ---------------------------------------------------------------- ink (held pad wipes it)
    def _need_ink(self):
        if self.ink is None:
            raise RuntimeError("No ink layer: the textured board needs OpenCV (pip install opencv-python).")

    def scribble(self, seed=0, n=6, u_range=C.WIPE_U, v_range=C.WIPE_V, inset=0.015) -> None:
        """Random smooth pen lines inside the wipe area (demo ink for the wipe)."""
        self._need_ink()
        rng = np.random.default_rng(seed)
        (ua, ub), (va, vb) = (u_range[0] + inset, u_range[1] - inset), (v_range[0] + inset, v_range[1] - inset)
        s = np.linspace(0, 1, 200)
        lines = []
        for _ in range(n):
            f, ph = rng.uniform(0.5, 2.5, 4), rng.uniform(0, 2 * np.pi, 4)
            x = 0.5 + 0.25 * np.sin(2 * np.pi * f[0] * s + ph[0]) + 0.2 * np.sin(2 * np.pi * f[1] * s + ph[1])
            y = 0.5 + 0.25 * np.sin(2 * np.pi * f[2] * s + ph[2]) + 0.2 * np.sin(2 * np.pi * f[3] * s + ph[3])
            lines.append(np.column_stack([ua + (ub - ua) * x, va + (vb - va) * y]))
        self.ink.draw_lines(lines)
        self.ink.changed = True

    def ink_fraction(self, u_range=C.WIPE_U, v_range=C.WIPE_V) -> float:
        """Share of the area (board frame, m) covered with ink. Ground truth, not from the camera."""
        self._need_ink()
        (c0, r1), (c1, r0) = self.ink.px([(u_range[0], v_range[0]), (u_range[1], v_range[1])]).round().astype(int)
        region = self.ink.ink[max(r0, 0):r1, max(c0, 0):c1]
        return float(region.mean()) if region.size else 0.0

    def _wipe_ink(self) -> None:
        """Pad pressing on the board removes the ink under its contact square."""
        if self.board_contact_force() < C.ERASE_MIN_FORCE:
            return
        import cv2
        d = self.data
        c, R = d.geom_xpos[self._pad], d.geom_xmat[self._pad].reshape(3, 3)
        w = C.PAD_CONTACT_WIDTH / 2
        corners = [c + w * (sx * R[:, 0] + sy * R[:, 1]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        uv = [self.board.to_board(p)[:2] for p in corners]
        pts = np.round(self.ink.px(uv) * 16).astype(np.int32)
        before = int(self.ink.ink.sum())
        cv2.fillConvexPoly(self.ink.ink, pts, 0, lineType=cv2.LINE_8, shift=4)
        if int(self.ink.ink.sum()) != before:
            self.ink.changed = True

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
