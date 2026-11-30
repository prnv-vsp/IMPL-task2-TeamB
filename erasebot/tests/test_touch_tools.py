"""Touch calibration per tool: the eraser pad gets its own touched plane (T_base_drawing_eraser), erasing jobs use
it, drawing keeps the pen's plane, and Undo for the eraser only removes the eraser's plane."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from erasebot import calibration
from erasebot.board import BoardGeometry
from erasebot.robot import link

W, H = 0.45, 0.30


def _T(z=0.0):
    T = np.eye(4)
    T[:3, 3] = [0.3, -0.15, z]
    return T


def _calibration_file(path, eraser_dz=None):
    T = _T()
    centres = {i: (T[:3, 3] + T[:3, :3] @ np.array(uv + (0.0,))).tolist()
               for i, uv in enumerate([(0.0, 0.0), (W, 0.0), (W, H), (0.0, H)])}
    data = {"T_base_drawing": T.tolist(), "marker_centres_base": centres}
    if eraser_dz is not None:
        data["T_base_drawing_eraser"] = _T(eraser_dz).tolist()
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False))


class Session(dict):
    """Streamlit session state stand-in: attribute and dict access."""
    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


class EraserPlaneTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "board_calibration.yaml"

    def tearDown(self):
        self.dir.cleanup()

    def test_eraser_jobs_use_the_eraser_plane(self):
        _calibration_file(self.path, eraser_dz=-0.002)                 # the pad met the board 2 mm lower
        g = BoardGeometry.from_calibration(self.path)
        self.assertIsNotNone(g.T_base_drawing_eraser)
        pen, eraser = link.board_for(g, "sim", "pen"), link.board_for(g, "sim", "eraser")
        p = pen.to_base(0.1, 0.1, 0.0)
        self.assertAlmostEqual(pen.height(p), 0.0, places=9)
        self.assertAlmostEqual(eraser.height(p), 0.002, places=9)       # 2 mm above the eraser's plane
        for c in eraser.corners:                                         # the markers, on the eraser's plane
            self.assertAlmostEqual(eraser.height(c), 0.0, places=9)
        self.assertTrue(np.allclose(link.board_for(g, "sim").T, pen.T))  # default: the pen's plane

    def test_without_eraser_touch_the_eraser_uses_the_drawing_plane(self):
        _calibration_file(self.path)
        g = BoardGeometry.from_calibration(self.path)
        self.assertIsNone(g.T_base_drawing_eraser)
        self.assertTrue(np.allclose(link.board_for(g, "sim", "eraser").T, link.board_for(g, "sim", "pen").T))

    def test_apply_and_undo_the_eraser_plane(self):
        from erasebot.ui import board_page, state
        _calibration_file(self.path)
        ss = Session(state.DEFAULTS)
        ss.log = []
        n = [0.0, 0.0, 1.0]
        ss.touch_report = {"backend": "sim", "tool": "eraser", "ok": True, "names": ["a", "b", "c"],
                           "heights": [-1.5, -1.5, -1.5], "fmax": [3.1, 3.2, 3.0], "offset": -1.5, "tilt": 0.0,
                           "residuals": [0.0, 0.0, 0.0], "n": n, "d": 0.0015,
                           "contacts": [[0.4, -0.2, -0.0015], [0.5, -0.2, -0.0015], [0.4, -0.3, -0.0015]]}
        with mock.patch.object(calibration, "CONFIG", self.path):
            board_page._touch_apply(ss)
            data = yaml.safe_load(self.path.read_text())
            self.assertIn("T_base_drawing_eraser", data)
            self.assertIn("touch_eraser", data)
            self.assertNotIn("touch", data)                              # the pen's plane is untouched
            self.assertTrue(np.allclose(data["T_base_drawing"], _T()))
            self.assertAlmostEqual(np.asarray(data["T_base_drawing_eraser"])[2, 3], -0.0015, places=9)
            g = state.board(ss)                                          # the UI's board carries both planes
            self.assertAlmostEqual(link.board_for(g, "sim", "eraser").height(_T()[:3, 3]), 0.0015, places=9)
            board_page._touch_undo(ss, "eraser")
            data = yaml.safe_load(self.path.read_text())
            self.assertNotIn("T_base_drawing_eraser", data)
            self.assertIsNone(state.board(ss).T_base_drawing_eraser)


class StandardCalibrationTests(unittest.TestCase):
    """config/board_calibration.yaml (tracked, the team's standard) -> config/board_calibration.local.yaml."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.shared = Path(self.dir.name) / "board_calibration.yaml"
        self.local = Path(self.dir.name) / "board_calibration.local.yaml"

    def tearDown(self):
        self.dir.cleanup()

    def write(self, path, stamp, eraser=False, extra=None):
        d = {"T_base_drawing": _T().tolist(), "stamp": stamp, **(extra or {})}
        if eraser:
            d["T_base_drawing_eraser"] = _T(0.014).tolist()
            d["touch_eraser"] = {"method": "test"}
        path.write_text(yaml.safe_dump(d))

    def test_no_local_copies_the_standard(self):
        self.write(self.shared, "2026-11-30 13:02:56", eraser=True)
        self.assertIn("copied", calibration.sync_from_shared(self.shared, self.local))
        self.assertIn("T_base_drawing_eraser", yaml.safe_load(self.local.read_text()))

    def test_a_standard_saved_later_replaces_an_older_local_with_a_backup(self):
        import os
        self.write(self.shared, "2026-11-30 13:02:56", eraser=True, extra={"standard_saved_at": "2099-01-01 00:00:00"})
        self.write(self.local, "2026-11-23 14:27:56")
        self.assertIn("team standard", calibration.sync_from_shared(self.shared, self.local))
        self.assertEqual(yaml.safe_load(self.local.read_text())["stamp"], "2026-11-30 13:02:56")
        backups = list(Path(self.dir.name).glob("*.bak.yaml"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(yaml.safe_load(backups[0].read_text())["stamp"], "2026-11-23 14:27:56")

    def test_a_newer_camera_stamp_alone_never_replaces_a_local_calibration(self):
        """The rule that lost the lab PC's eraser calibration: the standard's camera stamp was newer."""
        self.write(self.shared, "2026-11-30 13:02:56", eraser=True)
        self.write(self.local, "2026-11-23 14:27:56", extra={"touch_eraser": {"method": "made on the PC"}})
        self.assertIn("kept", calibration.sync_from_shared(self.shared, self.local))
        self.assertEqual(yaml.safe_load(self.local.read_text())["touch_eraser"]["method"], "made on the PC")

    def test_same_camera_calibration_gets_the_eraser_plane_and_keeps_its_pen_touch(self):
        self.write(self.shared, "2026-11-30 13:02:56", eraser=True)
        self.write(self.local, "2026-11-30 13:02:56", extra={"touch": {"method": "pen, on the PC"}})
        self.assertIn("eraser", calibration.sync_from_shared(self.shared, self.local))
        d = yaml.safe_load(self.local.read_text())
        self.assertIn("T_base_drawing_eraser", d)
        self.assertEqual(d["touch"]["method"], "pen, on the PC")

    def test_newer_local_calibration_is_kept(self):
        self.write(self.shared, "2026-11-30 13:02:56", eraser=True)
        self.write(self.local, "2026-12-02 09:00:00")
        self.assertIn("kept", calibration.sync_from_shared(self.shared, self.local))
        self.assertNotIn("T_base_drawing_eraser", yaml.safe_load(self.local.read_text()))

    def test_save_as_standard_and_take_it_on_another_pc(self):
        import os
        import time
        self.write(self.local, "2026-11-30 13:02:56", extra={"T_base_drawing_eraser": np.eye(4).tolist(),
                                                              "touch_eraser": {"method": "PC",
                                                                               "pad_below_hand_tcp_mm": 40.4}})
        calibration.save_as_standard(self.local, self.shared)
        other = Path(self.dir.name) / "other.local.yaml"                  # an older calibration on another PC
        self.write(other, "2026-11-30 13:02:56")
        old = time.time() - 3600
        os.utime(other, (old, old))
        self.assertIn("team standard", calibration.sync_from_shared(self.shared, other))
        self.assertEqual(yaml.safe_load(other.read_text())["touch_eraser"]["method"], "PC")
        # this PC itself: nothing to take over; a calibration made after the save stays
        self.assertNotIn("team standard", calibration.sync_from_shared(self.shared, self.local))
        self.write(other, "2026-12-01 09:00:00")
        self.assertIn("kept", calibration.sync_from_shared(self.shared, other))

    def test_the_standard_in_the_repo_is_valid(self):
        g = BoardGeometry.from_calibration(calibration.SHARED_CONFIG)
        self.assertIsNotNone(g.T_base_drawing_eraser)
        self.assertGreater(g.width_mm, 300)


if __name__ == "__main__":
    unittest.main()
