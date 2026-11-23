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
    try:                                                  # printed surface with real ArUco markers
        image = board_image(board, (u0, u1, v0, v1))
    except ImportError:                                   # no OpenCV: plain marker squares
        image = None
        for i, p in enumerate(board.corners):
            world.add_geom(name=f"marker{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=board.to_base(*board.to_board(p)[:2], 0.0005), quat=quat,
                           size=[C.ARUCO_SIZE / 2, C.ARUCO_SIZE / 2, 0.0005], rgba=[0.1, 0.1, 0.1, 1],
                           contype=0, conaffinity=0)
    if image is not None:
        _add_board_surface(spec, board, quat, (u0, u1, v0, v1), image)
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

    # --- Duster: handle end against the attachments' lip (fixed to the hand = firm grasp)
    duster = hand.add_body(name="duster", pos=[0, 0, C.DUSTER_HANDLE_END_FROM_FLANGE])
    duster.add_geom(name="duster_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="duster",
                    rgba=[0.35, 0.35, 0.42, 1], mass=C.DUSTER_MASS, **_VISUAL)
    duster.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0, 0, C.DUSTER_LENGTH - 0.004], size=[C.PAD_CONTACT_WIDTH / 2, 0.004],
                    rgba=[0.1, 0.4, 0.9, 0.6], mass=0, group=3,
                    friction=[0.3, 0.005, 0.0001], solref=[0.02, 1.5], priority=1)
    duster.add_site(name="tcp", pos=[0, 0, C.DUSTER_LENGTH], size=[0.004, 0, 0])
    for side in ("left", "right"):                        # the grasp is modelled as rigid
        spec.add_exclude(bodyname1=f"{side}_finger", bodyname2="duster")
    # (flat cylinder on the board gets several contact points: MuJoCo's multi-CCD is on by default)

    # Wrist camera looking along the tool axis (MuJoCo cameras look along their -z).
    # Camera x = hand y (image right), camera y = hand x (image up), camera z = -hand z.
    cam_quat = np.zeros(4)
    mujoco.mju_mat2Quat(cam_quat, np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float).flatten())
    cam_pos = np.asarray(C.CAM_POS_IN_HAND, float)
    hand.add_camera(name="wrist_cam", pos=cam_pos, quat=cam_quat, fovy=C.CAM_FOVY_DEG)
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, C.CAM_RES[0])
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, C.CAM_RES[1])
    return spec.compile()


def width_to_ctrl(width):
    """Franka gripper width (both fingers) -> Menagerie hand actuator command."""
    return np.clip(width / 2 / _FINGER_MAX, 0, 1) * 255


def init_data(model, data, q_arm, grip_width=C.GRIP_WIDTH):
    """Arm at q_arm, fingers closed on the duster handle."""
    data.qpos[:7] = q_arm
    data.qpos[FINGER_QPOS] = grip_width / 2
    data.ctrl[GRIPPER_CTRL] = width_to_ctrl(grip_width)
    mujoco.mj_forward(model, data)


def board_extent(board: Board):
    """(u0, u1, v0, v1): the board box in the drawing frame, the 4 corners + 5 cm margin."""
    cu, cv = np.array([board.to_board(p)[:2] for p in board.corners]).T
    return cu.min() - 0.05, cu.max() + 0.05, cv.min() - 0.05, cv.max() + 0.05


def board_image(board: Board, extent) -> np.ndarray:
    """RGB image of the board surface (u0..u1, v0..v1 in the drawing frame) with the
    4 ArUco markers (DICT_4X4_50, id i at corner i). Row 0 = largest v, column 0 = smallest u,
    so a marker's top edge faces +v (towards corner 3), as on the printed board. Needs OpenCV."""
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
    return img


def _add_board_surface(spec, board: Board, quat, extent, image):
    """Thin textured quad on the board's top face (visual only, the box still does the contact)."""
    u0, u1, v0, v1 = extent
    h, w = image.shape[:2]
    spec.add_texture(name="board_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     width=w, height=h, nchannel=3).data = image.tobytes()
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
    state = {"t_wall0": 0.0, "ink": -1}

    def on_tick(i):
        if not viewer.is_running():
            return False
        if i == 1:
            state["t_wall0"] = time.perf_counter()
        if i % 100 == 0 and robot.ink is not None and state["ink"] != robot.ink_version:
            robot.sync_texture()
            viewer.update_texture(robot.tex_id)
            state["ink"] = robot.ink_version
        if i % 16 == 0:
            viewer.sync()
            lag = robot.time() - (time.perf_counter() - state["t_wall0"])
            if lag > 0:
                time.sleep(lag)
    return on_tick


class MuJoCoRobot(RobotInterface):
    def __init__(self, board: Board, q0=C.Q_START):
        self.board = board
        self.model = build_model(board)
        self.data = mujoco.MjData(self.model)
        init_data(self.model, self.data, q0)

        self._tcp = self.model.site("tcp").id
        self._pad = self.model.geom("pad").id
        self._board = self.model.geom("board").id
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))
        self._t0 = 0.0
        self._tick = 0

        # Ink layer on the board texture (only with the textured board, i.e. OpenCV installed).
        # ink[row, col] = 1 where there is ink; row 0 = largest v, col 0 = smallest u.
        self.ink, self.ink_version, self.tex_id = None, 0, -1
        tid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "board_tex")
        if tid >= 0:
            m = self.model
            h, w, ch = m.tex_height[tid], m.tex_width[tid], m.tex_nchannel[tid]
            self.tex_id, self._tex_slice = tid, slice(m.tex_adr[tid], m.tex_adr[tid] + h * w * ch)
            self._tex_base = m.tex_data[self._tex_slice].reshape(h, w, ch).copy()
            self._tex_written = 0
            self.tex_extent = board_extent(board)
            self.ink = np.zeros((h, w), np.uint8)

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

    # ---------------------------------------------------------------- ink
    def _px(self, uv) -> np.ndarray:
        """Board (u, v) in m, N x 2 -> texture (col, row) in px, float."""
        u0, _, _, v1 = self.tex_extent
        uv = np.atleast_2d(np.asarray(uv, float))
        ppm = C.BOARD_TEX_PX_PER_MM * 1000.0
        return np.column_stack([(uv[:, 0] - u0) * ppm, (v1 - uv[:, 1]) * ppm])

    def _need_ink(self):
        if self.ink is None:
            raise RuntimeError("No ink layer: the textured board needs OpenCV (pip install opencv-python).")

    def draw_ink(self, lines, width=C.INK_WIDTH) -> None:
        """Draw polylines (each N x 2, board u, v in m) onto the board, like a whiteboard pen."""
        import cv2
        self._need_ink()
        th = max(1, round(width * C.BOARD_TEX_PX_PER_MM * 1000))
        for line in lines:
            pts = np.round(self._px(line) * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(self.ink, [pts], False, 1, thickness=th, lineType=cv2.LINE_8, shift=4)
        self.ink_version += 1

    def clear_ink(self) -> None:
        self._need_ink()
        self.ink[:] = 0
        self.ink_version += 1

    def scribble(self, seed=0, n=6, u_range=C.WIPE_U, v_range=C.WIPE_V, inset=0.015) -> None:
        """Random smooth pen lines inside the wipe area (demo ink for the wipe)."""
        rng = np.random.default_rng(seed)
        (ua, ub), (va, vb) = (u_range[0] + inset, u_range[1] - inset), (v_range[0] + inset, v_range[1] - inset)
        s = np.linspace(0, 1, 200)
        lines = []
        for _ in range(n):
            f, ph = rng.uniform(0.5, 2.5, 4), rng.uniform(0, 2 * np.pi, 4)
            x = 0.5 + 0.25 * np.sin(2 * np.pi * f[0] * s + ph[0]) + 0.2 * np.sin(2 * np.pi * f[1] * s + ph[1])
            y = 0.5 + 0.25 * np.sin(2 * np.pi * f[2] * s + ph[2]) + 0.2 * np.sin(2 * np.pi * f[3] * s + ph[3])
            lines.append(np.column_stack([ua + (ub - ua) * x, va + (vb - va) * y]))
        self.draw_ink(lines)

    def ink_fraction(self, u_range=C.WIPE_U, v_range=C.WIPE_V) -> float:
        """Share of the area (board frame, m) covered with ink. Ground truth, not from the camera."""
        self._need_ink()
        (c0, r1), (c1, r0) = self._px([(u_range[0], v_range[0]), (u_range[1], v_range[1])]).round().astype(int)
        region = self.ink[max(r0, 0):r1, max(c0, 0):c1]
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
        pts = np.round(self._px(uv) * 16).astype(np.int32)
        cv2.fillConvexPoly(self.ink, pts, 0, lineType=cv2.LINE_8, shift=4)
        self.ink_version += 1

    def sync_texture(self) -> bool:
        """Write the inked board into model.tex_data if it changed. Then a renderer must upload
        texture `tex_id` (viewer.update_texture / mjr_uploadTexture). Returns True if written."""
        if self.ink is None or self._tex_written == self.ink_version:
            return False
        img = self._tex_base.copy()
        img[self.ink.astype(bool), :3] = C.INK_RGB
        self.model.tex_data[self._tex_slice] = img.ravel()
        self._tex_written = self.ink_version
        return True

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
