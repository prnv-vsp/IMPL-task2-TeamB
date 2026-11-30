"""Wrist D435 colour camera in the MuJoCo sim, and ink on the board (ported from Zhenghao's
branch, f948190, onto this sim: the camera sits where Yash's URDF puts the real D435).

    ink = BoardInk(model, board)
    ink.draw_text("IMPL")                # or draw_lines([...]) in board (u, v) metres
    ink.sync()                           # before creating a camera or viewer (else cam.refresh())
    cam = WristCamera(model, data)
    rgb = cam.capture()                  # H x W x 3 uint8, what the D435 sees now

Zhenghao's photo interface on top:
    photo = cam.photo(ink)            # Photo: image (RGB), K, dist, T_base_camera, stamp
    pos, R = look_pose(board, cam, s.ee_rot)   # TCP target that puts the camera over the board
T_base_camera uses the OpenCV camera convention (x right, y down, z forward), so
    pixel ~ K @ (R_cam^T @ (p_base - t_cam)).

Needs OpenCV (the board texture with the ArUco markers is made with it).
"""
import time
from dataclasses import dataclass

import mujoco
import numpy as np

import config as C
from board import Board
from sim_robot import D435_GROUP, board_extent


# MuJoCo camera frame (x right, y up, looks along -z) -> OpenCV (x right, y down, looks along +z)
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


@dataclass
class Photo:
    image: np.ndarray            # H x W x 3 uint8 RGB
    K: np.ndarray                # 3x3 intrinsics
    dist: np.ndarray             # distortion coefficients (zeros: the sim has none)
    T_base_camera: np.ndarray    # 4x4 camera pose in the robot base frame (OpenCV convention)
    stamp: float                 # sim time (s)


class WristCamera:
    def __init__(self, model, data, name="wrist_cam"):
        self.model, self.data, self.name = model, data, name
        w, h = C.CAM_RES
        self.width, self.height = w, h
        self._cam = model.camera(name).id
        fy = (h / 2) / np.tan(np.radians(model.cam_fovy[self._cam]) / 2)
        self.K = np.array([[fy, 0, (w - 1) / 2], [0, fy, (h - 1) / 2], [0, 0, 1]])   # square px, centred
        self.dist = np.zeros(5)
        mujoco.mj_forward(model, data)
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.T_tcp_camera = None                            # fixed camera pose relative to the TCP site
        if sid >= 0:
            T_tcp = np.eye(4)
            T_tcp[:3, :3], T_tcp[:3, 3] = data.site_xmat[sid].reshape(3, 3), data.site_xpos[sid]
            self.T_tcp_camera = np.linalg.inv(T_tcp) @ self.pose()
        self._r = mujoco.Renderer(model, h, w)
        # The sim's lights would throw the arm's shadow on the board; a lab is lit diffusely.
        self._r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[D435_GROUP] = 0                 # the camera's own box

    def capture(self) -> np.ndarray:
        """RGB image of the current state (cheap enough for a photo, not for every 1 ms tick)."""
        mujoco.mj_forward(self.model, self.data)
        self._r.update_scene(self.data, camera=self.name, scene_option=self._opt)
        return self._r.render().copy()

    def capture_depth(self) -> np.ndarray:
        """Depth image in metres along the optical axis (like the D435 aligned depth)."""
        mujoco.mj_forward(self.model, self.data)
        self._r.enable_depth_rendering()
        try:
            self._r.update_scene(self.data, camera=self.name, scene_option=self._opt)
            return self._r.render().copy()
        finally:
            self._r.disable_depth_rendering()

    def render_view(self, cam: mujoco.MjvCamera) -> np.ndarray:
        """RGB from a free camera (a video of the scene), with this camera's renderer."""
        self._r.update_scene(self.data, camera=cam)
        return self._r.render().copy()

    def refresh(self, tex_id):
        """Upload a texture changed after this camera was made (BoardInk.sync)."""
        self._r._gl_context.make_current()
        mujoco.mjr_uploadTexture(self.model, self._r._mjr_context, tex_id)

    def pose(self) -> np.ndarray:
        """4x4 T_base_camera now (OpenCV convention)."""
        T = np.eye(4)
        T[:3, :3] = self.data.cam_xmat[self._cam].reshape(3, 3) @ _MJ_TO_CV
        T[:3, 3] = self.data.cam_xpos[self._cam]
        return T

    def photo(self, ink=None) -> Photo:
        """capture() with K and the camera pose (Zhenghao's Photo). ink: a BoardInk; if it changed
        since the last sync, it is synced and uploaded first."""
        if ink is not None and ink.changed:
            ink.sync()
            self.refresh(ink.tex_id)
        image = self.capture()
        return Photo(image, self.K.copy(), self.dist.copy(), self.pose(), float(self.data.time))

    def project(self, p_base) -> np.ndarray:
        """Base-frame point(s) (N x 3) -> pixel(s) (N x 2), with the current pose."""
        T = self.pose()
        p = (np.atleast_2d(p_base) - T[:3, 3]) @ T[:3, :3]     # = R^T (p - t), row-wise
        uv = p @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def close(self):
        self._r.close()


def look_pose(board: Board, cam: WristCamera, R_now, height=C.CAM_LOOK_HEIGHT):
    """TCP target (pos, R) so the camera looks straight down at the board centre from `height`.
    Tool axis into the board (as for wiping), turned about it so the image's long side runs
    along the board's long side (of the two ways, the one closer to R_now)."""
    R_tcp = board.tool_rotation(R_now)
    z = R_tcp[:, 2]
    corners = np.array([board.to_board(p)[:2] for p in board.corners])
    span_u, span_v = np.ptp(corners[:, 0]), np.ptp(corners[:, 1])
    long_axis = board.R[:, 0] if span_u >= span_v else board.R[:, 1]
    img_x = R_tcp @ cam.T_tcp_camera[:3, 0]                  # image right, in base frame
    if img_x @ long_axis < 0:
        long_axis = -long_axis
    ang = np.arctan2(np.cross(img_x, long_axis) @ z, img_x @ long_axis)
    k = np.array([[0, -z[2], z[1]], [z[2], 0, -z[0]], [-z[1], z[0], 0]])
    R_tcp = (np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k) @ R_tcp
    centre = np.mean([board.to_base(*board.to_board(p)[:2]) for p in board.corners], axis=0)
    p_cam = centre + board.normal * height
    pos = p_cam - R_tcp @ cam.T_tcp_camera[:3, 3]
    return pos, R_tcp


def detect_markers(image_rgb):
    """ArUco DICT_4X4_50 -> {id: 4x2 corners (px)}. Needs OpenCV."""
    import cv2
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY))
    return {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}


def marker_check(photo: Photo, board: Board):
    """Detect the board markers and compare their centres with where K and T_base_camera
    say they should be. Returns ({id: error px}, markers). Small errors = K and pose are right."""
    markers = detect_markers(photo.image)
    T = photo.T_base_camera
    errors = {}
    for i, c in markers.items():
        if board.corners is None or i >= len(board.corners):
            continue
        p = board.to_base(*board.to_board(board.corners[i])[:2])
        q = photo.K @ (T[:3, :3].T @ (p - T[:3, 3]))
        errors[i] = float(np.linalg.norm(q[:2] / q[2] - c.mean(axis=0)))
    return errors, markers


def save_photo(photo: Photo, path) -> None:
    """<path>.png (image) + <path>.yaml (K, dist, T_base_camera), for the vision side (erasebot)."""
    from pathlib import Path

    import yaml
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        cv2.imwrite(str(path.with_suffix(".png")), photo.image[:, :, ::-1])
    except ImportError:
        import matplotlib.pyplot as plt
        plt.imsave(path.with_suffix(".png"), photo.image)
    meta = {"K": photo.K.tolist(), "dist": photo.dist.tolist(), "T_base_camera": photo.T_base_camera.tolist(),
            "width": int(photo.image.shape[1]), "height": int(photo.image.shape[0]),
            "convention": "OpenCV camera frame (x right, y down, z forward), base frame in metres",
            "sim_time": photo.stamp, "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.with_suffix(".yaml").write_text(yaml.safe_dump(meta, sort_keys=False))


class BoardInk:
    """Ink drawn onto the board texture. ink[row, col] = 1 where there is ink
    (row 0 = largest v, col 0 = smallest u, as the texture)."""

    def __init__(self, model, board: Board):
        self.model, self.board = model, board
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "board_tex")
        if tid < 0:
            raise RuntimeError("No board texture: the sim board needs OpenCV (pip install opencv-python).")
        h, w, ch = model.tex_height[tid], model.tex_width[tid], model.tex_nchannel[tid]
        self.tex_id, self._slice = tid, slice(model.tex_adr[tid], model.tex_adr[tid] + h * w * ch)
        self._base = model.tex_data[self._slice].reshape(h, w, ch).copy()
        self.extent = board_extent(board)
        self.ink = np.zeros((h, w), np.uint8)
        self.changed = False                                # ink changed since the last sync()

    def px(self, uv) -> np.ndarray:
        """Board (u, v) in m, N x 2 -> texture (col, row), float."""
        u0, _, _, v1 = self.extent
        uv = np.atleast_2d(np.asarray(uv, float))
        ppm = C.BOARD_TEX_PX_PER_MM * 1000.0
        return np.column_stack([(uv[:, 0] - u0) * ppm, (v1 - uv[:, 1]) * ppm])

    def draw_lines(self, lines, width=C.INK_WIDTH):
        """Polylines (each N x 2, board u, v in m), like a whiteboard pen."""
        import cv2
        th = max(1, round(width * C.BOARD_TEX_PX_PER_MM * 1000))
        for line in lines:
            pts = np.round(self.px(line) * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(self.ink, [pts], False, 1, thickness=th, lineType=cv2.LINE_8, shift=4)

    def draw_text(self, text, centre_uv=None, height=0.08, width=C.INK_WIDTH):
        """Text written along +u (reading direction), letters `height` m tall, centred on centre_uv
        (default: the middle of the 4 corners)."""
        import cv2
        if centre_uv is None:
            centre_uv = np.mean([self.board.to_board(p)[:2] for p in self.board.corners], axis=0)
        ppm = C.BOARD_TEX_PX_PER_MM * 1000.0
        font, th = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(width * ppm))
        (tw, tht), _ = cv2.getTextSize(text, font, 1.0, th)
        scale = height * ppm / tht
        (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
        c, r = self.px(centre_uv)[0]
        cv2.putText(self.ink, text, (round(c - tw / 2), round(r + tht / 2)), font, scale, 1, th, cv2.LINE_8)

    def draw_image(self, path, size=0.30, centre_uv=None, width=C.INK_WIDTH, min_len_mm=15.0):
        """A picture drawn as pen lines: its edges (Canny), scaled to `size` m on the longer side,
        centred on centre_uv (default: the middle of the 4 corners). Edges shorter than
        min_len_mm are dropped (a pen drawing has no texture specks)."""
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        if centre_uv is None:
            centre_uv = np.mean([self.board.to_board(p)[:2] for p in self.board.corners], axis=0)
        ppm = C.BOARD_TEX_PX_PER_MM * 1000.0
        s = size * ppm / max(img.shape)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sd = max(float(img.std()), 4.0)                    # thresholds follow the picture's contrast
        edges = cv2.Canny(cv2.GaussianBlur(img, (0, 0), 1.5), 0.3 * sd, 0.7 * sd)
        n, lab, st, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= min_len_mm * ppm / 1000
        th = max(1, round(width * ppm))
        lines = cv2.dilate(keep[lab].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (th, th)))
        c, r = np.round(self.px(centre_uv)[0] - np.array(lines.shape[::-1]) / 2).astype(int)
        H, W = self.ink.shape
        r0, c0, r1, c1 = max(r, 0), max(c, 0), min(r + lines.shape[0], H), min(c + lines.shape[1], W)
        self.ink[r0:r1, c0:c1] |= lines[r0 - r:r1 - r, c0 - c:c1 - c]
        self.changed = True

    def erase_disk(self, centre_uv, radius, stays=None):
        """A round pad pressing at centre_uv (board u, v in m) wipes the ink under it, except where
        `stays` (bool, the ink's shape) is True: what this pass fails to wipe (smudge_field)."""
        c, r = self.px(centre_uv)[0]
        rr = radius * C.BOARD_TEX_PX_PER_MM * 1000.0
        x0, x1 = max(0, int(c - rr)), min(self.ink.shape[1], int(c + rr) + 1)
        y0, y1 = max(0, int(r - rr)), min(self.ink.shape[0], int(r + rr) + 1)
        if x1 > x0 and y1 > y0 and self.ink[y0:y1, x0:x1].any():
            yy, xx = np.mgrid[y0:y1, x0:x1]
            wipe = (xx - c) ** 2 + (yy - r) ** 2 <= rr * rr
            if stays is not None:
                wipe &= ~stays[y0:y1, x0:x1]
            if self.ink[y0:y1, x0:x1][wipe].any():
                self.ink[y0:y1, x0:x1][wipe] = 0
                self.changed = True

    def smudge_field(self, p_erase, rng, blob_mm=1.5):
        """Where one wipe pass leaves the ink: True on 1 - p_erase of the board, in blobs ~blob_mm wide
        (a pad that does not wipe everything leaves smudges, not single pixels)."""
        import cv2
        noise = cv2.GaussianBlur(rng.random(self.ink.shape).astype(np.float32), (0, 0),
                                 blob_mm * C.BOARD_TEX_PX_PER_MM)
        return noise > np.quantile(noise, p_erase)

    def draw_dot(self, centre_uv, radius=C.INK_WIDTH / 2):
        """A pen tip pressing at centre_uv (board u, v in m) leaves ink."""
        import cv2
        c, r = self.px(centre_uv)[0]
        cv2.circle(self.ink, (int(round(c)), int(round(r))), max(1, int(round(radius * C.BOARD_TEX_PX_PER_MM * 1000))), 1, -1)
        self.changed = True

    def clear(self):
        self.ink[:] = 0
        self.changed = True

    def sync(self):
        """Write the inked board into model.tex_data (cameras/viewers made later pick it up)."""
        img = self._base.copy()
        img[self.ink.astype(bool), :3] = C.INK_RGB
        self.model.tex_data[self._slice] = img.ravel()
        self.changed = False

    def ink_uv(self) -> np.ndarray:
        """(u, v) in m of every ink pixel: the ground truth to check a camera result against."""
        rows, cols = np.nonzero(self.ink)
        u0, _, _, v1 = self.extent
        ppm = C.BOARD_TEX_PX_PER_MM * 1000.0
        return np.column_stack([u0 + (cols + 0.5) / ppm, v1 - (rows + 0.5) / ppm])
