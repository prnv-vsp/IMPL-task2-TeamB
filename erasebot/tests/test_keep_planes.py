"""A new camera calibration keeps the touched planes; erasing on the robot needs an eraser plane; the eraser force
control does not take an early contact (far above the plan) for its zero; the last eraser calibration can be loaded."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from erasebot import calibration


def _new_camera_calibration(z=0.0):
    T = np.eye(4)
    T[:3, 3] = [0.3, -0.2, z]
    mc = {i: (T[:3, 3] + np.array([x, y, 0.0])).tolist() for i, (x, y) in enumerate([(0, 0), (0.4, 0), (0.4, 0.3), (0, 0.3)])}
    return {"T_base_drawing": T.tolist(), "marker_centres_base": mc, "stamp": "2026-11-30 16:00:00",
            "plane_normal_form": {"n": [0.0, 0.0, 1.0], "d": -z}}


class KeepPlanesTests(unittest.TestCase):
    def test_camera_calibration_keeps_eraser_and_pen_planes(self):
        old = {"touch_eraser": {"method": "Yash 15:33", "plane_normal_form": {"n": [0, 0, 1], "d": -0.034},
                                "pad_below_hand_tcp_mm": 40.4},
               "touch": {"method": "pen", "plane_normal_form": {"n": [0, 0, 1], "d": -0.002}}}
        new = _new_camera_calibration()
        kept = calibration.keep_touched_planes(old, new)
        self.assertEqual(sorted(kept), ["eraser", "pen"])
        self.assertAlmostEqual(np.asarray(new["T_base_drawing_eraser"])[2, 3], 0.034, places=9)
        self.assertAlmostEqual(np.asarray(new["T_base_drawing"])[2, 3], 0.002, places=9)        # pen plane
        self.assertAlmostEqual(np.asarray(new["T_base_drawing_camera"])[2, 3], 0.0, places=9)
        self.assertEqual(new["touch_eraser"]["pad_below_hand_tcp_mm"], 40.4)

    def test_save_backs_up_and_keeps(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "board_calibration.local.yaml"
            path.write_text(yaml.safe_dump({"touch_eraser": {"method": "x", "plane_normal_form": {"n": [0, 0, 1],
                                                                                            "d": -0.03}}}))
            cal = types.SimpleNamespace(to_yaml_dict=lambda method: _new_camera_calibration())
            calibration.save(cal, "camera", path)
            self.assertIn("T_base_drawing_eraser", yaml.safe_load(path.read_text()))
            self.assertEqual(len(list(Path(d).glob("*.bak.yaml"))), 1)

    def test_erasing_needs_an_eraser_plane(self):
        from erasebot.robot.runner import _need_eraser_plane
        job = types.SimpleNamespace(board=types.SimpleNamespace(T_base_drawing_eraser=None))
        with self.assertRaises(RuntimeError):
            _need_eraser_plane(job, dry=False)
        _need_eraser_plane(job, dry=True)                                # a dry run touches nothing
        job.board.T_base_drawing_eraser = np.eye(4)
        _need_eraser_plane(job, dry=False)

    def test_early_contact_is_not_the_zero(self):
        from erasebot.robot.pose_runner import ContactForceLimiter
        lim = ContactForceLimiter(lambda p: float(p[2]), [0, 0, 1], 10.0)
        for _ in range(500):                                             # well clear, in the air: 1 N estimate
            lim(np.array([0, 0, 0.05]), 1.0, 0.001)
        for _ in range(1000):                                            # still "50 mm above", but 15 N on it
            lim(np.array([0, 0, 0.05]), 16.0, 0.001)
        self.assertLess(abs(lim.f_air - 1.0), 0.1)                       # the zero stayed (it creeps until 3 N)
        self.assertGreater(lim.z_ref, 0.005)                             # and it lifts

    def test_load_the_last_eraser_calibration(self):
        from erasebot.ui import board_page
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "board_calibration.local.yaml"
            out = cfg.with_name(board_page.ERASER_CALIB_OUT)
            out.write_text(yaml.safe_dump({"pad_offset_nominal": 0.0404, "method": "duster pad touched 5 points",
                                           "stamp": "2026-11-30 15:33:36",
                                           "plane_normal_form": {"n": [0, 0, 1], "d": -0.034},
                                           "contacts": [{"point": "centre", "position": [0.3, -0.3, 0.034],
                                                         "from_board_plane_mm": 33.9, "peak_force_N": 10.1}],
                                           "residuals_mm": [0.1], "angle_to_board_plane_deg": 1.69}))
            ss = types.SimpleNamespace(touch_report=None, msg=None)
            with mock.patch.object(calibration, "CONFIG", cfg):
                board_page._load_last_eraser_calib(ss)
            self.assertEqual(ss.msg[0], "success")
            self.assertAlmostEqual(ss.touch_report["offset"], 33.9)
            self.assertAlmostEqual(ss.touch_report["pad_offset_mm"], 40.4)


if __name__ == "__main__":
    unittest.main()
