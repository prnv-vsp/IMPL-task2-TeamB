"""Render ArUco markers lying on a plane as a pinhole camera sees them.

Shared by the fake D435 in the simulation (sim/fake_camera.py) and by
`calibration_sim.py --selftest`, so both test the same detection code with the same images.
"""
import numpy as np
import cv2

ARUCO_DICT = cv2.aruco.DICT_4X4_50
D435_COLOR = dict(width=1280, height=720, fx=910.0, fy=910.0)   # close to a real D435 colour stream


def d435_intrinsics():
    w, h = D435_COLOR['width'], D435_COLOR['height']
    K = np.array([[D435_COLOR['fx'], 0, w / 2], [0, D435_COLOR['fy'], h / 2], [0, 0, 1]])
    return K, w, h


def board_layout(centres_xy, plane=(0.0, 0.0, -0.010)):
    """Marker centres on the plane z = a x + b y + c, and the marker axes (x along the board's
    x, y = normal x x). Returns ({id: centre}, ex, ey)."""
    a, b, c = plane
    centres = {i: np.r_[p, a * p[0] + b * p[1] + c] for i, p in enumerate(np.asarray(centres_xy, float))}
    n = np.array([-a, -b, 1.0]) / np.linalg.norm([-a, -b, 1.0])
    ex = np.array([1.0, 0.0, a]) / np.linalg.norm([1.0, 0.0, a])
    return centres, ex, np.cross(n, ex)


def marker_corners(centre, ex, ey, size):
    """3D corners in ArUco order TL, TR, BR, BL (marker x right, y up)."""
    h = size / 2
    return np.array([centre - h * ex + h * ey, centre + h * ex + h * ey,
                     centre + h * ex - h * ey, centre - h * ex - h * ey])


def render(R_cam, t_cam, K, width, height, centres, ex, ey, size, rng=None, background=235):
    """Grey image of the markers. R_cam, t_cam: camera optical frame in the base frame
    (z = viewing direction, x right, y down)."""
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    img = np.full((height, width), background, np.uint8)
    for i, c in centres.items():
        pc = (marker_corners(c, ex, ey, size) - t_cam) @ R_cam        # into the camera frame
        if np.any(pc[:, 2] <= 0.05):
            continue
        uv = (K @ (pc / pc[:, 2:3]).T).T[:, :2].astype(np.float32)
        if np.all(uv[:, 0] < 0) or np.all(uv[:, 0] > width) or np.all(uv[:, 1] < 0) or np.all(uv[:, 1] > height):
            continue
        m = cv2.aruco.generateImageMarker(dictionary, int(i), 300)
        # pixel centres are at integer coordinates, so the marker image spans -0.5 .. 299.5
        Hm = cv2.getPerspectiveTransform(np.float32([[-0.5, -0.5], [299.5, -0.5], [299.5, 299.5], [-0.5, 299.5]]), uv)
        warped = cv2.warpPerspective(m, Hm, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(m, 255), Hm, (width, height), borderValue=0)
        img[mask > 128] = warped[mask > 128]
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    if rng is not None:
        img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img
