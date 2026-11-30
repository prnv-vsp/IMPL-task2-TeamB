"""Position mode (like DrawBot): the commanded poses start at the current pose, never jump, either drive the
stroke's corners smoothly (rounded, no velocity jump) or stop at every point, and a stop request or the force stop
slows the path down smoothly."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import unittest

import numpy as np

from erasebot.board import BoardGeometry
from erasebot.drawing.strokes import Stroke
from erasebot.robot.plans import MotionSettings, SmoothPath, strokes_plan
from erasebot.robot.pose_runner import as_T, run_pose_control


class FlatBoard:
    normal = np.array([0.0, 0.0, 1.0])

    def height(self, p):
        return float(np.asarray(p, float)[2])

    def to_base(self, u, v, h=0.0):
        return np.array([u, v, h], float)

    def tool_rotation(self, R_now):
        return np.diag([1.0, -1.0, -1.0])


class _Dur:
    def to_sec(self):
        return 0.001


class FakeSession:
    """Stands in for libfranka's control object: the robot is exactly where it was commanded; `force(t)` is the
    estimated force along z."""

    def __init__(self, T0, force=lambda t: 0.0):
        self.T, self.t, self.force, self.cmds, self.finished = T0.copy(), 0.0, force, [], False

    def readOnce(self):
        self.t += 0.001
        s = type("S", (), {})()
        s.O_T_EE = self.T.reshape(-1, order="F").tolist()
        s.O_F_ext_hat_K = [0.0, 0.0, self.force(self.t), 0.0, 0.0, 0.0]
        return s, _Dur()

    def writeOnce(self, cmd):
        self.T = as_T(cmd.O_T_EE)
        self.cmds.append(self.T[:3, 3].copy())
        self.finished = cmd.motion_finished


def make_plan(smooth=False):
    g = BoardGeometry(width_mm=400, height_mm=300)
    strokes = [Stroke(points=[(100, 100), (150, 100), (150, 150)])]
    c, s = np.cos(0.4), np.sin(0.4)
    R0 = np.diag([1.0, -1.0, -1.0]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p0 = np.array([0.2, 0.1, 0.15])
    ms = MotionSettings(push_n=0.0, speed=0.05, depth=0.001, stop_at_points=not smooth, smooth=smooth)
    return strokes_plan(g, FlatBoard(), strokes, p0, R0, ms), p0, R0


class PoseRunnerTests(unittest.TestCase):
    def setUp(self):
        self.plan, p0, R0 = make_plan()
        self.T0 = np.eye(4)
        self.T0[:3, :3], self.T0[:3, 3] = R0, p0

    def run_session(self, force=lambda t: 0.0, stop_at=None, max_force=15.0):
        sess = FakeSession(self.T0, force)
        reason, log = run_pose_control(lambda: sess, self.plan, [0, 0, 1], max_force,
                                       lambda: stop_at is not None and sess.t >= stop_at, settle_s=0.5)
        return reason, np.array(sess.cmds), sess

    def test_smooth_from_the_current_pose_to_the_end(self):
        reason, P, sess = self.run_session()
        self.assertEqual(reason, "done")
        self.assertTrue(sess.finished)
        self.assertLess(np.linalg.norm(P[0] - self.T0[:3, 3]), 1e-4)          # no jump at the start
        v = np.diff(P, axis=0) / 0.001
        a = np.diff(v, axis=0) / 0.001
        self.assertLess(np.linalg.norm(v, axis=1).max(), 0.5)
        self.assertLess(np.linalg.norm(a, axis=1).max(), 5.0)                  # Franka: 13 m/s^2
        self.assertLess(np.linalg.norm(v[-1]), 1e-3)                           # at rest at the end
        # the stroke corner (150, 100) is passed at rest: the commanded speed there is ~0
        corner = np.array([0.15, 0.20, -0.001])                                # u = x, v = H - y, depth 1 mm
        k = int(np.argmin(np.linalg.norm(P - corner, axis=1)))
        self.assertLess(np.linalg.norm(P[k] - corner), 1e-4)
        self.assertLess(np.linalg.norm(v[min(k, len(v) - 1)]), 0.01)
        self.assertAlmostEqual(P[:, 2].min(), -0.001, places=6)                # pressed exactly 1 mm in

    def test_stop_request_slows_down_smoothly(self):
        reason, P, sess = self.run_session(stop_at=3.0)
        self.assertEqual(reason, "stopped by the user")
        v = np.diff(P, axis=0) / 0.001
        a = np.diff(v, axis=0) / 0.001
        self.assertLess(np.linalg.norm(v[-1]), 1e-3)
        self.assertLess(np.linalg.norm(a, axis=1).max(), 5.0)
        self.assertLess(sess.t, 3.0 + 0.4)

    def test_force_stop(self):
        reason, P, sess = self.run_session(force=lambda t: 0.5 + (20.0 if t > 2.0 else 0.0), max_force=15.0)
        self.assertTrue(reason.startswith("FORCE STOP"), reason)
        self.assertLess(sess.t, 2.0 + 0.4)
        self.assertLess(np.linalg.norm(np.diff(P, axis=0)[-1]) / 0.001, 1e-3)


def dynamics(P):
    v = np.diff(P, axis=0) / 0.001
    a = np.diff(v, axis=0) / 0.001
    j = np.diff(a, axis=0) / 0.001
    return v, a, j


class SmoothCornerTests(unittest.TestCase):
    """The default for position mode: corners rounded, speed continuous, no stop at the corners."""

    def sample(self, pts, v_max=0.05, **kw):
        p = SmoothPath(pts, v_max, **kw)
        return p, np.array([p.at(t) for t in np.arange(0.0, p.duration + 1e-3, 1e-3)])

    def test_square_corners_without_stop_or_jump(self):
        sq = [[0, 0, 0], [0.05, 0, 0], [0.05, 0.05, 0], [0, 0.05, 0], [0, 0, 0]]
        p, X = self.sample(sq)
        v, a, j = dynamics(X)
        speed = np.linalg.norm(v, axis=1)
        self.assertLess(speed.max(), 0.0505)
        self.assertLess(np.linalg.norm(a, axis=1).max(), 0.6)
        self.assertLess(np.linalg.norm(j, axis=1).max(), 2000.0)                # Franka: 6500 m/s^3
        for c in sq[1:-1]:                                                       # corners: cut <= 0.8 mm,
            k = int(np.argmin(np.linalg.norm(X - c, axis=1)))                     # passed at > 25 mm/s
            self.assertLess(np.linalg.norm(X[k] - c), 0.00081)
            self.assertGreater(speed[min(k, len(speed) - 1)], 0.025)
        self.assertLess(np.linalg.norm(X[-1] - sq[-1]), 1e-6)
        self.assertLess(speed[0], 1e-3)
        self.assertLess(speed[-1], 1e-3)
        self.assertLess(p.duration, 0.2 / 0.05 + 0.5)                            # ~ length / speed

    def test_reversal_stops_exactly_at_the_point(self):
        p, X = self.sample([[0, 0, 0], [0.03, 0, 0], [0, 0, 0]])
        v, a, _ = dynamics(X)
        self.assertAlmostEqual(X[:, 0].max(), 0.03, places=6)
        self.assertLess(np.linalg.norm(a, axis=1).max(), 0.6)

    def test_sampled_curve_keeps_full_speed(self):
        al = np.linspace(0, 2 * np.pi, 200)
        p, X = self.sample(np.c_[0.02 * np.cos(al), 0.02 * np.sin(al), 0 * al])
        v, a, _ = dynamics(X)
        self.assertGreater(np.linalg.norm(v, axis=1).max(), 0.049)
        self.assertLess(np.abs(np.linalg.norm(X[:, :2], axis=1) - 0.02).max(), 1e-4)

    def test_pose_session_smooth_and_faster(self):
        plan, p0, R0 = make_plan(smooth=True)
        stop_plan = make_plan(smooth=False)[0]
        self.assertLess(plan.duration, stop_plan.duration)
        T0 = np.eye(4)
        T0[:3, :3], T0[:3, 3] = R0, p0
        sess = FakeSession(T0)
        reason, _ = run_pose_control(lambda: sess, plan, [0, 0, 1], 15.0, lambda: False, settle_s=0.5)
        self.assertEqual(reason, "done")
        P = np.array(sess.cmds)
        v, a, j = dynamics(P)
        self.assertLess(np.linalg.norm(P[0] - p0), 1e-4)
        self.assertLess(np.linalg.norm(a, axis=1).max(), 5.0)
        self.assertLess(np.linalg.norm(j, axis=1).max(), 6500.0)
        self.assertLess(np.linalg.norm(v[-1]), 1e-3)
        corner = np.array([0.15, 0.20, -0.001])
        k = int(np.argmin(np.linalg.norm(P - corner, axis=1)))
        self.assertLess(np.linalg.norm(P[k] - corner), 0.00081)
        self.assertGreater(np.linalg.norm(v[min(k, len(v) - 1)]), 0.02)          # no stop at the corner

    def test_runner_default_is_smooth(self):
        from erasebot.robot.runner import _corners
        ms = MotionSettings(push_n=0.0, speed=0.05)
        _corners(ms, {})
        self.assertTrue(ms.smooth and not ms.stop_at_points)
        ms = MotionSettings(push_n=0.0, speed=0.05)
        _corners(ms, {"position_corners": "stop"})
        self.assertTrue(ms.stop_at_points)


class EraserForceLimitTests(unittest.TestCase):
    """Erasing in position control over a board that rises to 7 mm above the calibrated plane (stiff pad,
    3 N/mm): without the limiter the force runs into the 20 N stop; with it the force stays near the limit."""

    def erase(self, limit, surface=None):
        from erasebot.robot.pose_runner import ContactForceLimiter
        g = BoardGeometry(width_mm=400, height_mm=300)
        strokes = [Stroke(points=[(60, 150), (340, 150)], tool="eraser")]
        R0 = np.diag([1.0, -1.0, -1.0])
        p0 = np.array([0.2, 0.15, 0.10])
        ms = MotionSettings(push_n=0.0, speed=0.05, depth=0.001, smooth=True)
        plan = strokes_plan(g, FlatBoard(), strokes, p0, R0, ms)
        T0 = np.eye(4)
        T0[:3, :3], T0[:3, 3] = R0, p0
        if surface is None:
            surface = lambda x: 0.007 * min(max((x - 0.06) / 0.28, 0.0), 1.0)  # 0 -> 7 mm higher along the stroke

        class RisingBoard(FakeSession):
            def readOnce(self):
                st, d = super().readOnce()
                x, z = self.T[0, 3], self.T[2, 3]
                st.O_F_ext_hat_K = [0.0, 0.0, 0.4 + 3000.0 * max(0.0, surface(x) - z), 0.0, 0.0, 0.0]
                return st, d

        sess = RisingBoard(T0)
        lim = ContactForceLimiter(FlatBoard().height, [0, 0, 1], limit) if limit else None
        reason, log = run_pose_control(lambda: sess, plan, [0, 0, 1], 20.0, lambda: False, settle_s=0.3,
                                       limiter=lim)
        P = np.array(sess.cmds)
        f = np.array([3000.0 * max(0.0, surface(p[0]) - p[2]) for p in P])
        return reason, f, P, lim

    def test_without_the_limiter_the_force_runs_into_the_stop(self):
        reason, f, _, _ = self.erase(None)
        self.assertIn("FORCE STOP", reason)

    def test_with_the_limiter_the_force_stays_near_the_limit(self):
        reason, f, P, lim = self.erase(10.0)
        self.assertEqual(reason, "done")
        self.assertLess(f.max(), 13.0)
        self.assertGreater(lim.z_max, 0.003)                     # it lifted the pad
        v = np.diff(P, axis=0) / 0.001
        a = np.diff(v, axis=0) / 0.001
        self.assertLess(np.linalg.norm(a, axis=1).max(), 5.0)    # no jumps in the command
        self.assertLess(np.linalg.norm(v[-1]), 1e-3)

    def test_board_10mm_higher_touched_before_the_plan_expects_it(self):
        """As on the FR3 (2026-11-30, tracking error 19 mm): the pad meets the board while the plan is still above
        the plane. The first limiter learnt that contact as its zero and never lifted (22.8 N)."""
        reason, f, P, lim = self.erase(10.0, surface=lambda x: 0.010)
        self.assertEqual(reason, "done")
        self.assertLess(f.max(), 13.0)
        self.assertGreater(lim.z_max, 0.007)                     # 11 mm too deep - 3.3 mm for 10 N = 7.7 mm


    def test_board_lower_than_the_plane_the_pad_is_pressed_to_the_force(self):
        """As on the FR3 (2026-11-30, 0.3 N mean): the planned depth barely reaches the board. The force control
        presses deeper until the set force."""
        reason, f, P, lim = self.erase(10.0, surface=lambda x: -0.003)        # board 3 mm below the plane
        self.assertEqual(reason, "done")
        self.assertGreater(lim.wipe_force_mean, 7.0)
        self.assertLess(f.max(), 13.0)
        self.assertLess(lim.z_min, -0.004)                                     # pressed deeper than planned
        self.assertGreater(lim.z_min, -0.0101)                                 # at most 10 mm

    def test_no_board_at_all_presses_at_most_10mm_deeper(self):
        reason, f, P, lim = self.erase(10.0, surface=lambda x: -0.5)
        self.assertEqual(reason, "done")
        self.assertGreater(lim.z_min, -0.0101)


if __name__ == "__main__":
    unittest.main()
