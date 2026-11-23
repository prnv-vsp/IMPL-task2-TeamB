"""Go to home pose: the joint path is smooth, slow, ends exactly at the target, and slows down smoothly on stop."""
import unittest

import numpy as np

from erasebot.robot import home
from erasebot.robot.joint_move import PEAK_SPEED, STOP_S, MinJerkPath, check, duration

DT = 0.001


def run(path, stop_at=None):
    qs, t = [], 0.0
    while True:
        t += DT
        if stop_at is not None and t >= stop_at:
            path.stop(t)
        q, done = path.step(t, DT)
        qs.append(q)
        if done:
            return np.array(qs), t


class JointMoveTests(unittest.TestCase):
    def setUp(self):
        self.q0 = np.radians([-48.9, 0.1, 3.6, -54.6, 0.1, 59.1, 91.5])
        self.q1 = home.q_rad(home.DEFAULT_DEG)

    def test_reaches_the_target_slowly_and_smoothly(self):
        T = duration(self.q0, self.q1)
        qs, t = run(MinJerkPath(self.q0, self.q1, T))
        np.testing.assert_allclose(qs[-1], self.q1, atol=1e-12)
        v = np.diff(qs, axis=0) / DT
        a = np.diff(v, axis=0) / DT
        self.assertLessEqual(np.abs(v).max(), PEAK_SPEED + 1e-3)
        self.assertLess(np.abs(v[[0, -1]]).max(), 1e-3)            # starts and ends at rest
        self.assertLess(np.abs(np.diff(a, axis=0)).max() / DT, 50)  # jerk well below the robot's limits

    def test_stop_slows_down_smoothly(self):
        T = duration(self.q0, self.q1)
        qs, t = run(MinJerkPath(self.q0, self.q1, T), stop_at=T / 2)
        v = np.diff(qs, axis=0) / DT
        self.assertLess(np.abs(v[-1]).max(), 1e-3)                  # at rest at the end
        self.assertLess(t, T / 2 + STOP_S + 0.01)                   # within the stop time
        a = np.diff(v, axis=0) / DT
        self.assertLess(np.abs(a).max(), 3.0)                       # no braking jolt (rad/s^2)
        self.assertFalse(np.allclose(qs[-1], self.q1))              # really stopped short

    def test_checks(self):
        self.assertEqual(check(self.q0, self.q1, home.LIMITS_DEG), [])
        self.assertTrue(check(self.q0, self.q0 + [4.0, 0, 0, 0, 0, 0, 0], home.LIMITS_DEG))   # > 180 deg swing
        bad = np.radians(home.DEFAULT_DEG)
        bad[3] = np.radians(-4.0)                                                       # joint 4 at its limit
        self.assertTrue(check(self.q0, bad, home.LIMITS_DEG))


if __name__ == "__main__":
    unittest.main()
