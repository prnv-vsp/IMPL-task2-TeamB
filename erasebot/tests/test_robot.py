"""Robot side: the stroke plan (pure), and one short run in the MuJoCo simulation (skipped without MuJoCo)."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import time
import unittest

import numpy as np

from erasebot.board import BoardGeometry
from erasebot.contracts import Job, JobSettings
from erasebot.drawing.strokes import Stroke, StrokeList
from erasebot.robot.plans import MotionSettings, PathPlan, strokes_plan, work_area_uv


class FlatBoard:
    """Pranav's Board interface for a board lying flat at z = 0, origin at the base."""
    normal = np.array([0.0, 0.0, 1.0])

    def to_base(self, u, v, h=0.0):
        return np.array([u, v, h], float)

    def to_board(self, p):
        return np.asarray(p, float)

    def tool_rotation(self, R_now):
        return np.diag([1.0, -1.0, -1.0])


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.g = BoardGeometry(width_mm=400, height_mm=300)
        self.strokes = [Stroke(points=[(100, 100), (150, 100), (150, 150)]), Stroke(points=[(200, 200), (250, 200)])]
        self.ms = MotionSettings(push_n=3.0, speed=0.05)
        c, s = np.cos(0.5), np.sin(0.5)           # tool roughly pointing down, turned 29 deg: a real start
        self.R0 = np.diag([1.0, -1.0, -1.0]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.plan = strokes_plan(self.g, FlatBoard(), self.strokes, [0.3, 0.0, 0.4], self.R0, self.ms)

    def test_plan_is_continuous_and_ends_up(self):
        p = self.plan
        ts = np.linspace(0, p.duration, 4000)
        pos = np.array([p(t)[0] for t in ts])
        self.assertLess(np.abs(np.diff(pos, axis=0)).max(), 0.005)       # no jumps
        np.testing.assert_allclose(pos[0], [0.3, 0.0, 0.4], atol=1e-9)
        self.assertAlmostEqual(pos[-1][2], self.ms.entry)

    def test_pushes_only_on_the_strokes(self):
        p = self.plan
        for t in np.linspace(0, p.duration, 3000):
            pos, R, f = p(t)
            if f > 0.01:
                self.assertLessEqual(pos[2], 1e-9)                       # pushing only at/below the surface
            if pos[2] > 0.001:
                self.assertEqual(f, 0.0)
        # the strokes are followed at full force, below the surface by `depth`, in drawing coordinates
        u, v = self.g.to_drawing(150, 125)
        hits = [p(t) for t in np.linspace(0, p.duration, 20000)]
        near = [h for h in hits if np.hypot(h[0][0] - u, h[0][1] - v) < 1e-3]
        self.assertTrue(near)
        self.assertTrue(all(abs(f - 3.0) < 1e-9 and abs(pos[2] + self.ms.depth) < 1e-9 for pos, _, f in near))

    def test_stroke_index_and_orientation(self):
        p = self.plan
        self.assertEqual(p.stroke_at(0.0), -1)
        self.assertEqual(p.stroke_at(p.duration), 1)
        R_end = p(p.duration)[1]
        np.testing.assert_allclose(R_end, np.diag([1.0, -1.0, -1.0]), atol=1e-9)

    def test_dry_run_stays_above_the_board(self):
        ms = MotionSettings(push_n=3.0, speed=0.05, hover=0.05)
        p = strokes_plan(self.g, FlatBoard(), self.strokes, [0.3, 0.0, 0.4], self.R0, ms)
        for t in np.linspace(0, p.duration, 3000):
            pos, _, f = p(t)
            self.assertEqual(f, 0.0)
            self.assertGreaterEqual(pos[2], 0.05 - 1e-9)

    def test_work_area(self):
        u, v = work_area_uv(self.g, self.strokes)
        self.assertAlmostEqual(u[0], 0.1)
        self.assertAlmostEqual(u[1], 0.25)
        self.assertAlmostEqual(v[0], 0.1)          # y 200 mm -> v = (300 - 200) / 1000
        self.assertAlmostEqual(v[1], 0.2)

    def test_empty_plan_refused(self):
        with self.assertRaises(ValueError):
            strokes_plan(self.g, FlatBoard(), [], [0, 0, 0.4], np.eye(3), self.ms)
        self.assertEqual(PathPlan(np.eye(3), np.eye(3)).duration, 0.0)


class HomeTests(unittest.TestCase):
    def test_save_load_and_checks(self):
        import tempfile
        from pathlib import Path
        from erasebot.robot import home
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "robot_home.json"
            self.assertEqual(home.load(f)["q_deg"], home.DEFAULT_DEG)          # no file: ready pose
            home.save([10, -30, 0, -120, 0, 95, 40], "test", f)
            self.assertEqual(home.load(f)["q_deg"], [10, -30, 0, -120, 0, 95, 40])
            self.assertEqual(home.parse("0; -45 0,-135, 0, 90 45"), home.DEFAULT_DEG)
            with self.assertRaises(ValueError):
                home.parse("1, 2, 3")
            with self.assertRaises(ValueError):
                home.check([0, -45, 0, 0, 0, 90, 45])                          # joint 4 at 0 deg: outside


class RobotProcessTests(unittest.TestCase):
    def test_real_path_in_its_own_process_with_the_fake_robot(self):
        """UI side -> robot process -> Pranav's loop on his fake pylibfranka (MuJoCo) -> status back; stop works."""
        from erasebot.robot import link
        try:
            link.sim_robot_class()
        except link.LinkError as exc:
            self.skipTest(str(exc))
        from erasebot.contracts import Job, JobSettings
        from erasebot.robot.worker import ProcessRunner
        os.environ["ERASEBOT_FAKE_FRANKA"] = "1"
        self.addCleanup(os.environ.pop, "ERASEBOT_FAKE_FRANKA", None)
        g = BoardGeometry.from_calibration(str(link.IMPEDANCE_DIR / "calib" / "sim_board.yaml"))
        r = ProcessRunner()
        r.start(Job(StrokeList(g.width_mm, g.height_mm, None, [Stroke(points=[(150, 150), (300, 150)])]), g,
                    JobSettings(backend="real", robot_ip="fake", extra={"dry_run": True, "dry_height": 0.05}), "dry"))
        end = time.time() + 120
        while r.status().running and time.time() < end and r.status().progress < 0.3:
            time.sleep(0.2)
        self.assertTrue(r.status().forces, "no live status from the robot process")
        r.stop()
        while r.status().running and time.time() < end:
            time.sleep(0.2)
        self.assertEqual(r.status().state, "stopped", r.status().message)


    def test_relative_square_needs_no_board(self):
        """Yash's run_square --relative through the robot process, on the fake robot, without a calibration."""
        from erasebot.robot import link
        try:
            link.sim_robot_class()
        except link.LinkError as exc:
            self.skipTest(str(exc))
        from erasebot.contracts import Job, JobSettings
        from erasebot.robot.worker import ProcessRunner
        os.environ["ERASEBOT_FAKE_FRANKA"] = "1"
        self.addCleanup(os.environ.pop, "ERASEBOT_FAKE_FRANKA", None)
        g = BoardGeometry()
        r = ProcessRunner()
        r.start(Job(StrokeList(g.width_mm, g.height_mm, None, []), g,
                    JobSettings(backend="real", robot_ip="fake",
                                extra={"mode": "relative_square", "size_m": 0.05, "speed_m_s": 0.10}), "square"))
        end = time.time() + 120
        while r.status().running and time.time() < end:
            time.sleep(0.2)
        s = r.status()
        self.assertEqual(s.state, "done", s.message + "\n" + "\n".join(s.log))
        self.assertTrue(any("test square (no board)" in line for line in s.log))


class SimRunTests(unittest.TestCase):
    def test_one_line_in_mujoco(self):
        from erasebot.robot import link
        try:
            link.sim_robot_class()
        except link.LinkError as exc:
            self.skipTest(str(exc))
        from erasebot.fakes import FakeBoardWorld
        from erasebot.robot.runner import ImpedanceRunner
        g = BoardGeometry()                                   # = Pranav's simulated board, 450 x 300 mm
        world = FakeBoardWorld(g)
        world.clear()
        strokes = StrokeList(g.width_mm, g.height_mm, None, [Stroke(points=[(150, 150), (250, 150)])])
        runner = ImpedanceRunner("sim", world=world, speed=0)
        runner.start(Job(strokes, g, JobSettings(backend="sim", force_n=3.0, speed_mm_s=50), "line"))
        end = time.time() + 120
        while runner.status().running and time.time() < end:
            time.sleep(0.2)
        status = runner.status()
        self.assertEqual(status.state, "done", status.message + "\n" + "\n".join(status.log))
        ink = world.snapshot()
        ppm = world.px_per_mm
        row = ink[int(150 * ppm) - 6:int(150 * ppm) + 6, int(160 * ppm):int(240 * ppm)].any(axis=0)
        self.assertGreater(row.mean(), 0.8, "the line was not drawn along most of its length")
        self.assertFalse(ink[:int(100 * ppm)].any(), "ink far away from the line")


if __name__ == "__main__":
    unittest.main()
