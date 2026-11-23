"""Pen stand calibration: both methods give the same slot poses."""
import unittest

import cv2
import numpy as np

from erasebot.station import (StandLayout, check_slots, marker_pose_in_camera, slots_from_camera,
                              slots_from_marker, slots_from_taught)

K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def project_marker(T_cam_marker, size_mm):
    s = size_mm / 2000
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
    rvec = cv2.Rodrigues(T_cam_marker[:3, :3])[0]
    px, _ = cv2.projectPoints(obj, rvec, T_cam_marker[:3, 3], K, None)
    return px.reshape(4, 2)


class StationTests(unittest.TestCase):
    def setUp(self):
        self.layout = StandLayout(marker_size_mm=30, pitch_mm=50, first_slot_mm=(40, 0), grasp_height_mm=60)
        # stand marker flat on the table at (0.5, 0.3, 0.02), turned 30 deg about base z
        self.T_base_marker = transform(rot_z(np.radians(30)), [0.5, 0.3, 0.02])

    def test_slots_from_marker_geometry(self):
        slots = slots_from_marker(self.T_base_marker, self.layout)
        self.assertEqual(sorted(slots), [1, 2, 3, 4])
        first = np.array(slots[1].as_list()[:3])
        expect = np.array([0.5, 0.3, 0.02]) + rot_z(np.radians(30)) @ [0.04, 0, 0.06]
        np.testing.assert_allclose(first, expect, atol=1e-9)
        self.assertAlmostEqual(slots[1].yaw, np.radians(30))
        self.assertEqual(check_slots(slots), [])

    def test_upside_down_marker_is_refused(self):
        T = transform(np.diag([1.0, -1.0, -1.0]), [0.5, 0.3, 0.0])
        with self.assertRaises(ValueError):
            slots_from_marker(T, self.layout)

    def test_camera_pose_round_trip(self):
        # camera 40 cm above the marker, looking straight down (camera z = -base z), a little off to the side
        R_cam = np.diag([1.0, -1.0, -1.0]) @ rot_z(np.radians(10)).T
        T_base_cam = transform(R_cam.T, [0.45, 0.25, 0.42])
        T_cam_marker = np.linalg.inv(T_base_cam) @ self.T_base_marker
        corners = project_marker(T_cam_marker, self.layout.marker_size_mm)
        np.testing.assert_allclose(marker_pose_in_camera(corners, 30, K)[:3, 3], T_cam_marker[:3, 3], atol=1e-3)
        got = slots_from_camera(corners, self.layout, K, T_base_cam)
        want = slots_from_marker(self.T_base_marker, self.layout)
        for g, w in zip(got.values(), want.values()):
            np.testing.assert_allclose(g.as_list()[:3], w.as_list()[:3], atol=2e-3)   # 2 mm
            self.assertAlmostEqual(g.yaw, w.yaw, places=2)

    def test_taught_slots_and_checks(self):
        taught = {i: [0.4 + 0.05 * (i - 1), 0.3, 0.08, None] for i in range(1, 5)}
        slots = slots_from_taught(taught)
        self.assertAlmostEqual(slots[1].yaw, 0.0)              # row direction
        self.assertEqual(check_slots(slots), [])
        taught[3][2] += 0.02
        self.assertTrue(check_slots(slots_from_taught(taught)))
        with self.assertRaises(ValueError):
            slots_from_taught({1: taught[1], 2: taught[1]})    # same point twice
        with self.assertRaises(ValueError):
            slots_from_taught({5: [0, 0, 0, 0]})

    def test_one_taught_slot_is_enough(self):
        slots = slots_from_taught({2: [0.45, 0.3, 0.08, 0.5]})
        self.assertEqual(list(slots), [2])
        self.assertAlmostEqual(slots[2].yaw, 0.5)
        self.assertEqual(check_slots(slots), [])
        with self.assertRaises(ValueError):
            slots_from_taught({2: [0.45, 0.3, 0.08]})        # no yaw and no row
        two = slots_from_taught({1: [0.4, 0.3, 0.08, None], 3: [0.5, 0.3, 0.08, None]})
        self.assertEqual(check_slots(two), [])                  # 100 mm over 2 slot numbers = 50 mm per slot

    def test_pen_marker_grasp_point(self):
        from erasebot.station import grasp_from_camera, grasp_from_tool_marker
        T_base_cap = transform(rot_z(np.radians(-20)), [0.42, 0.31, 0.15])      # cap marker 15 cm above the table
        g = grasp_from_tool_marker(T_base_cap, grasp_below_marker_mm=25)
        np.testing.assert_allclose(g.as_list()[:3], [0.42, 0.31, 0.125], atol=1e-9)
        self.assertAlmostEqual(g.yaw, np.radians(-20))
        R_cam = np.diag([1.0, -1.0, -1.0])
        T_base_cam = transform(R_cam, [0.40, 0.30, 0.45])
        corners = project_marker(np.linalg.inv(T_base_cam) @ T_base_cap, 11)
        g2 = grasp_from_camera(corners, 11, 25, K, T_base_cam)
        np.testing.assert_allclose(g2.as_list()[:3], g.as_list()[:3], atol=3e-3)

    def test_json_round_trip(self):
        from erasebot.station import slots_from_json, slots_to_json
        slots = slots_from_marker(self.T_base_marker, self.layout)
        self.assertEqual(slots_from_json(slots_to_json(slots)), slots)


if __name__ == "__main__":
    unittest.main()
