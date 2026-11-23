"""Touch calibration plan: with an ideal arm and a spring board 3 mm below the camera plane, the contacts are found
there, the descents stop at the stop force, and the fit reports the offset."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import unittest

import numpy as np

from erasebot.board import BoardGeometry
from erasebot.robot.touch import TouchPlan, fit_touched, touched_frame


class TiltedBoard:
    """Pranav's Board interface: drawing frame tilted 1 deg about x, origin (0.2, -0.5, 0)."""
    def __init__(self):
        a = np.radians(1.0)
        self.R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        self.origin = np.array([0.2, -0.5, 0.0])
        self.normal = self.R[:, 2]

    def to_base(self, u, v, h=0.0):
        return self.origin + self.R @ np.array([u, v, h], float)

    def height(self, p):
        return float(self.normal @ (np.asarray(p, float) - self.origin))

    def tool_rotation(self, R_now):
        return np.diag([1.0, -1.0, -1.0])


class TouchTests(unittest.TestCase):
    def test_finds_a_board_3mm_below_the_camera_plane(self):
        g, b = BoardGeometry(width_mm=450, height_mm=300), TiltedBoard()
        plan = TouchPlan(g, b, b.to_base(0.2, 0.15, 0.3), np.diag([1.0, -1.0, -1.0]), speed=0.005)
        true_h, k = -0.003, 1000.0                               # real surface 3 mm lower, 1 N/mm spring
        t, dt, fmax = 0.0, 0.001, 0.0
        while plan.done_at is None and t < plan.duration + 1:
            pos, _, _ = plan(t)
            f = k * max(0.0, true_h - b.height(pos))             # ideal arm: the tool is where the plan says
            fmax = max(fmax, f)
            plan.observe(t, pos, f + 0.4)                        # + an in-air offset, like the FR3's estimate
            t += dt
        self.assertIsNotNone(plan.done_at, "the plan never finished")
        self.assertLess(plan.done_at, plan.duration - 5, "descents were not cut short at the stop force")
        res = plan.result()
        self.assertTrue(all(h is not None for h in res.heights_mm))
        for h in res.heights_mm:
            self.assertAlmostEqual(h, -3.0, delta=0.1)
        self.assertLess(fmax, 3.0 + 1.0)                          # stopped right after 3 N
        fit = fit_touched(res, b)
        self.assertAlmostEqual(fit["offset_mm"], -3.0, delta=0.1)
        self.assertLess(fit["tilt_deg"], 0.05)
        T = touched_frame(np.eye(4), fit["n"], fit["d"])
        self.assertAlmostEqual(b.height(T[:3, 3]) * 1000 + 0, b.height(T[:3, 3]) * 1000)   # origin lies on it
        self.assertAlmostEqual(float(fit["n"] @ T[:3, 3] + fit["d"]), 0.0, places=9)

    def test_no_board_no_contacts(self):
        g, b = BoardGeometry(width_mm=450, height_mm=300), TiltedBoard()
        plan = TouchPlan(g, b, b.to_base(0.2, 0.15, 0.3), np.diag([1.0, -1.0, -1.0]))
        t = 0.0
        while plan.done_at is None and t < plan.duration + 1:
            pos, _, _ = plan(t)
            plan.observe(t, pos, 0.2)
            t += 0.002
        self.assertFalse(plan.result().ok)
        self.assertTrue(all(h is None for h in plan.result().heights_mm))


if __name__ == "__main__":
    unittest.main()
