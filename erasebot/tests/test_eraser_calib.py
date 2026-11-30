"""Eraser calibration in the UI = Yash's calibration/tcp_calibration_duster.py run as a subprocess. Tested with a
stand-in script (the real one needs the robot and ROS): the "Start? [y/N]" answer, its output in the job log, the
result, the UI report and applying it as the eraser plane; and Stop."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from erasebot.board import BoardGeometry
from erasebot.contracts import Job, JobSettings
from erasebot.drawing.strokes import StrokeList
from erasebot.robot.runner import ImpedanceRunner

STAND_IN = r'''
import argparse, sys, time, yaml
ap = argparse.ArgumentParser()
for a in ("--ip", "--board", "--pad-offset", "--offset", "--below", "--stop-force", "--out"):
    ap.add_argument(a)
ap.add_argument("--slow", action="store_true")
a = ap.parse_args()
if input("Duster held ... Start? The arm will move. [y/N] ").strip().lower() != "y":
    sys.exit("aborted, the arm did not move")
names = ["centre", "near P0", "near P1", "near P2", "near P3"]
if "SLOW" in a.board:
    time.sleep(30)
contacts = []
for k, n in enumerate(names):
    p = [0.3 + 0.05 * k, -0.3, -0.010]
    print(f"  {n:9s} contact at {p}  (+14.0 mm from the board plane; peak 10.1 N; in-air force 0.9 N)", flush=True)
    contacts.append({"point": n, "position": p, "from_board_plane_mm": 14.0, "in_air_force_N": 0.9,
                     "peak_force_N": 10.1})
yaml.safe_dump({"tool": "duster", "pad_offset_nominal": float(a.pad_offset), "method": "stand-in",
                "plane_normal_form": {"n": [0.0, 0.0, 1.0], "d": 0.010}, "contacts": contacts,
                "residuals_mm": [0.0] * 5, "angle_to_board_plane_deg": 0.5, "stamp": "2026-11-30 15:00:00"},
               open(a.out, "w"))
print(f"Saved {a.out}")
'''


class Session(dict):
    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


class EraserCalibTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        (d / "tcp_calibration_duster.py").write_text(STAND_IN)
        self.board_file, self.out = d / "board.yaml", d / "eraser_calibration.local.yaml"
        self.board_file.write_text("x: 1\n")

    def tearDown(self):
        self.dir.cleanup()

    def job(self, board_file=None):
        g = BoardGeometry(width_mm=400, height_mm=300, T_base_drawing=np.eye(4))
        st = JobSettings(backend="real", tool="eraser", robot_ip="0.0.0.0",
                         extra={"mode": "eraser_calib", "calib_dir": self.dir.name,
                                "board_file": str(board_file or self.board_file), "out_file": str(self.out),
                                "pad_offset_m": 0.0404, "offset_m": 0.04, "below_m": 0.03, "stop_force_n": 10.0})
        return Job(StrokeList(400, 300, None, []), g, st, "Touch calibration, eraser")

    def test_runs_the_script_and_returns_its_result(self):
        r = ImpedanceRunner("real")
        r._run(self.job())
        s = r.status()
        self.assertEqual(s.state, "done", s.message)
        self.assertIn("5 contacts", s.message)
        self.assertTrue(any("--pad-offset 0.0404" in line for line in s.log))
        self.assertEqual(sum("contact at" in line for line in s.log), 5)
        res = r.result["eraser_calib"]
        self.assertAlmostEqual(res["pad_offset_nominal"], 0.0404)

        from erasebot.ui import board_page, state
        rep = board_page._eraser_calib_report(r.result)
        self.assertEqual(rep["tool"], "eraser")
        self.assertAlmostEqual(rep["offset"], 14.0)
        self.assertAlmostEqual(rep["pad_offset_mm"], 40.4)
        # applying it: the eraser plane in the local calibration, the eraser length set to the one it was touched with
        from erasebot import calibration
        cfg = Path(self.dir.name) / "board_calibration.local.yaml"
        T = np.eye(4)
        cfg.write_text(yaml.safe_dump({"T_base_drawing": T.tolist(), "marker_centres_base": {
            i: (T[:3, 3] + np.array([x, y, 0.0])).tolist() for i, (x, y) in
            enumerate([(0, 0), (0.4, 0), (0.4, 0.3), (0, 0.3)])}}))
        ss = Session(state.DEFAULTS)
        ss.log, ss.touch_report, ss.eraser_tip_mm = [], rep, 31.0
        with mock.patch.object(calibration, "CONFIG", cfg):
            board_page._touch_apply(ss)
        data = yaml.safe_load(cfg.read_text())
        self.assertAlmostEqual(np.asarray(data["T_base_drawing_eraser"])[2, 3], -0.010, places=9)
        self.assertIn("stand-in", data["touch_eraser"]["method"])
        self.assertAlmostEqual(ss.eraser_tip_mm, 40.4)

    def test_stop_interrupts_the_script(self):
        slow = Path(self.dir.name) / "SLOW_board.yaml"
        slow.write_text("x: 1\n")
        r = ImpedanceRunner("real")
        t = threading.Thread(target=r._run, args=(self.job(slow),))
        t0 = time.time()
        t.start()
        time.sleep(1.5)
        r.stop()
        t.join(10)
        self.assertFalse(t.is_alive())
        self.assertLess(time.time() - t0, 8)
        self.assertEqual(r.status().state, "stopped", r.status().message)


PEN_STAND_IN = r'''
import argparse, sys, yaml
ap = argparse.ArgumentParser()
for a in ("--ip", "--board", "--pen-length", "--contact-force", "--stop-force", "--speed", "--reflex-force", "--out"):
    ap.add_argument(a)
a = ap.parse_args()
if input("Start? The arm will move. [y/N] ").strip().lower() != "y":
    sys.exit("aborted, the arm did not move")
contacts = []
for k, n in enumerate(["centre", "near P0", "near P1", "near P2", "near P3"]):
    p = [0.3 + 0.05 * k, -0.3, -0.002]
    print(f"  {n:9s} contact at {p}  (-2.00 mm from the camera plane; peak 3.1 N)", flush=True)
    contacts.append({"point": n, "position": p, "from_camera_plane_mm": -2.0, "in_air_force_N": 0.5,
                     "peak_force_N": 3.1})
yaml.safe_dump({"pen_length_nominal": float(a.pen_length), "pen_length_estimate": 0.088,
                "touched_plane": {"n": [0.0, 0.0, 1.0], "d": 0.002}, "contacts": contacts,
                "residuals_mm": [0.0] * 5, "angle_to_camera_plane_deg": 0.3, "stamp": "2026-11-30 16:30:00"},
               open(a.out, "w"))
'''


class PenCalibTests(unittest.TestCase):
    def test_pen_runs_yashs_tcp_calibration_and_applies(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "tcp_calibration.py").write_text(PEN_STAND_IN)
            out = d / "pen_calibration.local.yaml"
            g = BoardGeometry(width_mm=400, height_mm=300, T_base_drawing=np.eye(4))
            st = JobSettings(backend="real", tool="pen", robot_ip="0.0.0.0",
                             extra={"mode": "pen_calib", "calib_dir": str(d), "board_file": str(d / "b.yaml"),
                                    "out_file": str(out), "pen_length_m": 0.090, "contact_force_n": 1.0,
                                    "stop_force_n": 3.0, "speed_m_s": 0.002})
            r = ImpedanceRunner("real")
            r._run(Job(StrokeList(400, 300, None, []), g, st, "Touch calibration, pen"))
            s = r.status()
            self.assertEqual(s.state, "done", s.message)
            self.assertTrue(any("tcp_calibration.py" in l and "--pen-length 0.0900" in l for l in s.log))
            self.assertIn("pen_calib", r.result)

            from erasebot import calibration
            from erasebot.ui import board_page, state
            rep = board_page._calib_report(r.result)
            self.assertEqual(rep["tool"], "pen")
            self.assertAlmostEqual(rep["offset"], -2.0)
            cfg = d / "board_calibration.local.yaml"
            T = np.eye(4)
            cfg.write_text(yaml.safe_dump({"T_base_drawing": T.tolist(), "marker_centres_base": {
                i: [x, y, 0.0] for i, (x, y) in enumerate([(0, 0), (0.4, 0), (0.4, 0.3), (0, 0.3)])}}))
            ss = Session(state.DEFAULTS)
            ss.log, ss.touch_report, ss.pen_tip_mm = [], rep, 80.0
            with mock.patch.object(calibration, "CONFIG", cfg):
                board_page._touch_apply(ss)
            data = yaml.safe_load(cfg.read_text())
            self.assertAlmostEqual(np.asarray(data["T_base_drawing"])[2, 3], -0.002, places=9)   # drawing: touched
            self.assertAlmostEqual(data["touch"]["pen_tip_below_hand_tcp_mm"], 90.0)
            self.assertAlmostEqual(ss.pen_tip_mm, 90.0)


if __name__ == "__main__":
    unittest.main()
