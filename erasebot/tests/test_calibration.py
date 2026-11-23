"""Board calibration (port of Yash's): camera chain and the one-shot fit on synthetic images."""
import unittest

import cv2
import numpy as np

from erasebot.board import BoardGeometry
from erasebot.calibration import T_hand_camera, calibrate, fit_plane_triples
from erasebot.contracts import CameraFrame

K = np.array([[915.0, 0, 640], [0, 915.0, 360], [0, 0, 1]])


def render(T_base_cam, T_base_drawing, W, H, s=0.05):
    """A white 1280x720 image with the 4 board markers drawn where the camera sees them."""
    img = np.full((720, 1280, 3), 235, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    T_cam_base = np.linalg.inv(T_base_cam)
    for i, (u, v) in {0: (0, 0), 1: (W, 0), 2: (W, H), 3: (0, H)}.items():
        tag = cv2.cvtColor(cv2.aruco.generateImageMarker(d, i, 120), cv2.COLOR_GRAY2RGB)
        tag = cv2.copyMakeBorder(tag, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        q = s / 2 * 160 / 120                                       # quad incl. the white border
        quad = np.array([[u - q, v + q, 0], [u + q, v + q, 0], [u + q, v - q, 0], [u - q, v - q, 0], ])
        pts = (T_cam_base @ T_base_drawing @ np.c_[quad, np.ones(4)].T)[:3].T
        px = (K @ (pts / pts[:, 2:]).T).T[:, :2].astype(np.float32)
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [159, 0], [159, 159], [0, 159]]), px)
        warped = cv2.warpPerspective(tag, M, (1280, 720), borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((160, 160), 255, np.uint8), M, (1280, 720)) > 0
        img[mask] = warped[mask]
    return img


class CalibrationTests(unittest.TestCase):
    def test_camera_on_the_hand(self):
        T = T_hand_camera(1)
        np.testing.assert_allclose(T[:3, 2], [0, 0, 1], atol=1e-9)            # looks along hand +z
        self.assertAlmostEqual(T[0, 3], 0.05, delta=0.002)                       # 50 mm from the hand axis
        self.assertTrue(0.045 < T[2, 3] < 0.065)                                 # between mount face and glass

    def test_triple_planes_flat(self):
        P = np.array([[0.1, -0.5, -0.01], [0.6, -0.5, -0.01], [0.6, -0.2, -0.01], [0.1, -0.2, -0.01]])
        n, d, res, triples = fit_plane_triples(P)
        np.testing.assert_allclose(n, [0, 0, 1], atol=1e-12)
        self.assertAlmostEqual(d, 0.01)
        self.assertEqual(len(triples), 4)

    def test_one_shot_recovers_the_board(self):
        # board slightly tilted, on the robot's right; camera ~0.55 m above it looking down
        a = np.radians(2.0)
        T_bd = np.eye(4)
        T_bd[:3, :3] = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        T_bd[:3, 3] = [0.15, -0.60, -0.01]
        W, H = 0.45, 0.30
        T_bc = np.eye(4)
        T_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])                               # optical z = down
        T_bc[:3, 3] = [0.15 + W / 2, -0.60 + H / 2, 0.55]
        img = render(T_bc, T_bd, W, H)
        frames = [CameraFrame(img, 0.0, K=K, dist=np.zeros(5))] * 3
        cal = calibrate(frames, T_bc, 50.0)
        self.assertEqual(cal.warnings, [])
        np.testing.assert_allclose(cal.T_base_drawing[:3, 3], T_bd[:3, 3], atol=0.004)
        self.assertGreater(float(cal.T_base_drawing[:3, 2] @ T_bd[:3, 2]), np.cos(np.radians(1.0)))
        w, h = cal.size_mm
        self.assertAlmostEqual(w, 450, delta=4)
        self.assertAlmostEqual(h, 300, delta=4)
        import yaml
        data = cal.to_yaml_dict("test")
        board = data["board"]                                    # what Yash's tcp_calibration.py reads
        corners = np.array([board["corners"][i] for i in (0, 1, 2, 3)])
        self.assertAlmostEqual(board["edges"][0]["length"] * 1000, w, delta=3)
        np.testing.assert_allclose(corners @ np.array(board["normal"]) + data["plane_normal_form"]["d"], 0, atol=1e-9)
        g = BoardGeometry.from_calibration(yaml.safe_dump(data))   # Pranav's / Yash's format
        self.assertAlmostEqual(g.width_mm, w, delta=0.2)


if __name__ == "__main__":
    unittest.main()
