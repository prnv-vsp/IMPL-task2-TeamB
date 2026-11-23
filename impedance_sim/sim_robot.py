"""MuJoCo backend: FR3 + Franka Hand (as a mass) + duster + whiteboard.

The board comes from a calibration YAML (same format as the real calibrations),
so sim and real share one code path.
"""
import time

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

    # Hand (one solid block standing in for the Franka Hand) on the flange.
    link7 = spec.body("fr3_link7")
    hand = link7.add_body(name="hand", pos=[0, 0, 0.107], quat=_HAND_QUAT)
    hand.add_geom(name="hand_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.04],
                  size=[0.03, 0.10, 0.03], rgba=[0.9, 0.9, 0.9, 1], mass=C.HAND_MASS,
                  contype=0, conaffinity=0)
    hand.add_site(name="hand_tcp", pos=[0, 0, C.HAND_TCP_FROM_FLANGE], size=[0.004, 0, 0])

    # Wrist camera looking along the tool axis (MuJoCo cameras look along their -z).
    # Camera x = hand y (image right), camera y = hand x (image up), camera z = -hand z.
    cam_quat = np.zeros(4)
    mujoco.mju_mat2Quat(cam_quat, np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float).flatten())
    cam_pos = np.asarray(C.CAM_POS_IN_HAND, float)
    hand.add_camera(name="wrist_cam", pos=cam_pos, quat=cam_quat, fovy=C.CAM_FOVY_DEG)
    hand.add_geom(name="camera_body", type=mujoco.mjtGeom.mjGEOM_BOX,     # D435 housing, behind the lens
                  pos=cam_pos - [0, 0, 0.0135], size=[0.0125, 0.045, 0.0125],
                  rgba=[0.15, 0.15, 0.17, 1], mass=0.0, contype=0, conaffinity=0)
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, C.CAM_RES[0])
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, C.CAM_RES[1])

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
        self.data.qpos[:7] = q0
        mujoco.mj_forward(self.model, self.data)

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

    def board_contact_force(self) -> float:
        """Normal force between pad and board (N), raw (flickers every 1 ms)."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if {c.geom1, c.geom2} == {self._pad, self._board}:
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                total += f6[0]
        return total
