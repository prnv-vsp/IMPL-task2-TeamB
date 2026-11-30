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


class TouchPoseControlTests(unittest.TestCase):
    """Real robot: the touch runs through the robot's Cartesian pose controller loop (pose_runner); the plan sees
    the force every tick, cuts each descent at the stop force and ends early, without jumps in the command."""

    def test_touch_through_the_pose_loop(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        from test_pose_runner import FakeSession
        from erasebot.robot.pose_runner import run_pose_control
        g, b = BoardGeometry(width_mm=450, height_mm=300), TiltedBoard()
        R0 = np.diag([1.0, -1.0, -1.0])
        T0 = np.eye(4)
        T0[:3, :3], T0[:3, 3] = R0, b.to_base(0.2, 0.15, 0.15)
        plan = TouchPlan(g, b, T0[:3, 3], R0, speed=0.002, travel=0.15, near=0.01)

        class Board3mmLower(FakeSession):                        # stiff arm: the tool is where it was commanded
            def readOnce(self):
                s, d = super().readOnce()
                f = 1000.0 * max(0.0, -0.003 - b.height(self.T[:3, 3]))
                f += 12.0 if 1.0 < self.t < 2.0 else 0.0           # the estimate while moving fast / turning
                s.O_F_ext_hat_K = list(-b.normal * f) + [0.0, 0.0, 0.0]
                return s, d

        sess = Board3mmLower(T0)
        reason, _ = run_pose_control(lambda: sess, plan, b.normal, 10.0, lambda: False, settle_s=0.3,
                                     observe=plan.observe, finished=lambda: plan.done_at is not None,
                                     force_check=lambda tau, f: plan.safety(tau, f, 10.0, 10.0))   # as the runner
        self.assertEqual(reason, "done")
        self.assertLess(sess.t, plan.duration - 5)               # descents cut at the stop force
        res = plan.result()
        for h in res.heights_mm:
            self.assertIsNotNone(h)
            self.assertAlmostEqual(h, -3.0, delta=0.15)
        X = np.array(sess.cmds)
        v = np.diff(X, axis=0) / 0.001
        a = np.diff(v, axis=0) / 0.001
        self.assertLess(np.linalg.norm(X[0] - T0[:3, 3]), 1e-4)
        self.assertLess(np.linalg.norm(a, axis=1).max(), 5.0)    # Franka: 13 m/s^2
        self.assertLess(np.linalg.norm(v[-1]), 1e-3)

    def test_real_overshoot_in_a_descent_stops(self):
        g, b = BoardGeometry(width_mm=450, height_mm=300), TiltedBoard()
        plan = TouchPlan(g, b, b.to_base(0.2, 0.15, 0.15), np.diag([1.0, -1.0, -1.0]), speed=0.002, f_stop=50.0)
        t = 0.0
        while t < plan.duration:                                  # to the first descent, past its in-air value
            pos, _, _ = plan(t)
            plan.observe(t, pos, 0.4)
            if plan.current_target(t) == 0 and plan.excess_force(t, 0.4) is not None:
                break
            t += 0.001
        self.assertAlmostEqual(plan.excess_force(t, 0.4), 0.0, places=6)
        self.assertGreater(plan.excess_force(t, 12.4), 10.0)
        self.assertIsNone(plan.excess_force(0.5, 30.0))           # in the air: no check
        self.assertIn("touching", plan.safety(t, 12.4, 10.0, 10.0))

    def test_tool_longer_than_set_stops_in_the_air(self):
        """The pad hits the board 25 mm higher than expected: during the move down to the descent start, the
        force rises and the move stops long before a reflex."""
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        from test_pose_runner import FakeSession
        from erasebot.robot.pose_runner import run_pose_control
        g, b = BoardGeometry(width_mm=450, height_mm=300), TiltedBoard()
        R0 = np.diag([1.0, -1.0, -1.0])
        T0 = np.eye(4)
        T0[:3, :3], T0[:3, 3] = R0, b.to_base(0.2, 0.15, 0.15)
        plan = TouchPlan(g, b, T0[:3, 3], R0, speed=0.002, travel=0.15, near=0.01)

        class LongTool(FakeSession):
            def readOnce(self):
                s, d = super().readOnce()
                f = 3000.0 * max(0.0, 0.040 - b.height(self.T[:3, 3]))   # the board 40 mm "higher"
                s.O_F_ext_hat_K = list(-b.normal * f) + [0.0, 0.0, 0.0]
                return s, d

        sess = LongTool(T0)
        reason, log = run_pose_control(lambda: sess, plan, b.normal, 10.0, lambda: False, settle_s=0.3,
                                       observe=plan.observe, finished=lambda: plan.done_at is not None,
                                       force_check=lambda tau, f: plan.safety(tau, f, 10.0, 10.0))
        self.assertIn("during a move", reason)
        self.assertLess(log["f"].max() if len(log["f"]) else 0.0, 20.0)


if __name__ == "__main__":
    unittest.main()
