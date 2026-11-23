"""Wrist camera in the MuJoCo sim: takes a photo as the RealSense on the Franka Hand would.

    cam = WristCamera(robot)          # robot = MuJoCoRobot
    photo = cam.capture()             # Photo: image (RGB), K, dist, T_base_camera, stamp
    pos, R = look_pose(board, cam, s.ee_rot)   # TCP target that puts the camera over the board

T_base_camera uses the OpenCV camera convention (x right, y down, z forward), so
    pixel ~ K @ (R_cam^T @ (p_base - t_cam))
holds for any point p_base, same as for the real camera with a hand-eye calibration.
"""
import time
from dataclasses import dataclass

import mujoco
import numpy as np

import config as C
from board import Board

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
    def __init__(self, robot, name="wrist_cam", size=C.CAM_RES):
        self.robot, self.name = robot, name
        self.width, self.height = size
        m = robot.model
        self._cam = m.camera(name).id
        self._renderer = mujoco.Renderer(m, self.height, self.width)
        # The sim's single overhead light would throw the arm's shadow onto the board;
        # a lab has diffuse light, so the camera renders without shadows (the viewer keeps them).
        self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self._ink_seen = 0                                   # ink_version this renderer has uploaded
        fy = (self.height / 2) / np.tan(np.radians(m.cam_fovy[self._cam]) / 2)
        self.K = np.array([[fy, 0, (self.width - 1) / 2],      # square pixels, principal point centred
                           [0, fy, (self.height - 1) / 2],
                           [0, 0, 1]])
        self.dist = np.zeros(5)
        # Fixed camera pose relative to the TCP site (both are on the hand).
        T_tcp = self._site_pose(robot.data)
        self.T_tcp_camera = np.linalg.inv(T_tcp) @ self.pose()

    def pose(self) -> np.ndarray:
        """4x4 T_base_camera now (OpenCV convention)."""
        d = self.robot.data
        T = np.eye(4)
        T[:3, :3] = d.cam_xmat[self._cam].reshape(3, 3) @ _MJ_TO_CV
        T[:3, 3] = d.cam_xpos[self._cam]
        return T

    def _site_pose(self, d) -> np.ndarray:
        sid = self.robot.model.site("tcp").id
        T = np.eye(4)
        T[:3, :3] = d.site_xmat[sid].reshape(3, 3)
        T[:3, 3] = d.site_xpos[sid]
        return T

    def capture(self) -> Photo:
        """Render the current state. Cheap enough for a photo, NOT for every 1 ms tick."""
        d = self.robot.data
        mujoco.mj_forward(self.robot.model, d)              # make sure the poses match qpos
        r = self.robot
        if r.ink is not None and self._ink_seen != r.ink_version:   # ink drawn / wiped since last photo
            r.sync_texture()
            self._renderer._gl_context.make_current()
            mujoco.mjr_uploadTexture(r.model, self._renderer._mjr_context, r.tex_id)
            self._ink_seen = r.ink_version
        self._renderer.update_scene(d, camera=self._cam)
        image = self._renderer.render().copy()
        return Photo(image, self.K.copy(), self.dist.copy(), self.pose(), float(d.time))

    def project(self, p_base) -> np.ndarray:
        """Base-frame point(s) (N x 3) -> pixel(s) (N x 2), with the current pose."""
        T = self.pose()
        p = (np.atleast_2d(p_base) - T[:3, 3]) @ T[:3, :3]     # = R^T (p - t), row-wise
        uv = p @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def close(self):
        self._renderer.close()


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
