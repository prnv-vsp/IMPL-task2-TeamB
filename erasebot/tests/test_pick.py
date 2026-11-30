"""Pick the eraser by its marker (erasebot/robot/pick.py) against fakes: the moves, the force stop on the way down,
a failed grasp, the reach check, the look pose, and that a pick plan driven through the pose controller loop starts
at the current pose without a jump."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import unittest

import numpy as np

from erasebot import calibration
from erasebot.robot import pick as P
from erasebot.robot.pose_runner import run_pose_control
from test_pose_runner import FakeSession

MARKER = np.array([0.45, -0.20, 0.03])


class FakeArm:
    """The commanded pose follows each plan to its end, or stops part way down if `block_at` (z) is reached."""

    def __init__(self, block_at=None, grasp_ok=True):
        c, s = np.cos(0.3), np.sin(0.3)
        self.T = np.eye(4)
        self.T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])
        self.T[:3, 3] = [0.35, 0.0, 0.45]
        self.block_at, self.grasp_ok, self.calls = block_at, grasp_ok, []

    def read_pose(self):
        return self.T.copy()

    def run_line(self, plan, max_force, what):
        self.calls.append((what, max_force))
        p_end, R_end, _ = plan(plan.duration)
        if self.block_at is not None and what == "down onto the tool" and p_end[2] < self.block_at:
            self.T[:3, 3] = [p_end[0], p_end[1], self.block_at]
            return f"FORCE STOP: 6.0 N along the board normal > {max_force:g} N"
        self.T[:3, :3], self.T[:3, 3] = R_end, p_end
        return "done"

    def gripper_open(self):
        self.calls.append(("open", None))

    def gripper_grasp(self):
        self.calls.append(("grasp", self.T[:3, 3].copy()))
        return self.grasp_ok, 0.0044 if self.grasp_ok else 0.0


class PickTests(unittest.TestCase):
    def run_pick(self, arm):
        return P.pick(arm.read_pose, arm.run_line, arm.gripper_open, arm.gripper_grasp, P.grasp_point(MARKER),
                      log=lambda *_: None)

    def test_picks_straight_down_and_lifts(self):
        arm = FakeArm()
        ok, msg = self.run_pick(arm)
        self.assertTrue(ok, msg)
        whats = [w for w, _ in arm.calls]
        self.assertEqual(whats, ["open", "to above the tool", "down onto the tool", "grasp", "up with the tool"])
        grasp_at = arm.calls[3][1]
        self.assertTrue(np.allclose(grasp_at, MARKER - [0, 0, 0.009]))          # hand TCP 9 mm below the marker
        self.assertTrue(np.allclose(arm.T[:3, 3], grasp_at + [0, 0, P.LIFT]))
        self.assertTrue(np.allclose(arm.T[:3, 2], [0, 0, -1]))                  # hand pointing down
        self.assertEqual(dict(arm.calls)["down onto the tool"], P.DESCENT_STOP_N)

    def test_something_in_the_way_no_grasp(self):
        arm = FakeArm(block_at=MARKER[2] + 0.03)
        ok, msg = self.run_pick(arm)
        self.assertFalse(ok)
        self.assertIn("FORCE STOP", msg)
        whats = [w for w, _ in arm.calls]
        self.assertNotIn("grasp", whats)
        self.assertEqual(whats[-1], "back up")

    def test_failed_grasp_opens_and_backs_up(self):
        arm = FakeArm(grasp_ok=False)
        ok, msg = self.run_pick(arm)
        self.assertFalse(ok)
        self.assertIn("grasp failed", msg)
        self.assertEqual([w for w, _ in arm.calls][-2:], ["open", "back up"])

    def test_out_of_reach_refused_before_moving(self):
        arm = FakeArm()
        with self.assertRaises(ValueError):
            P.pick(arm.read_pose, arm.run_line, arm.gripper_open, arm.gripper_grasp, [0.9, 0.0, 0.0])
        self.assertEqual(arm.calls, [])

    def test_look_pose_puts_the_camera_above_the_marker(self):
        Th = calibration.T_hand_camera()
        p, R = P.look_target(MARKER, np.eye(3), Th, 0.20)
        cam = p + R @ (Th[:3, 3] - [0, 0, P.HAND_TCP_BELOW_FLANGE])
        self.assertTrue(np.allclose(cam, MARKER + [0, 0, 0.20], atol=1e-9))
        self.assertTrue(np.allclose(R @ Th[:3, 2], [0, 0, -1], atol=1e-9))     # looking straight down

    def test_pick_move_through_the_pose_loop_starts_without_a_jump(self):
        arm = FakeArm()
        T0 = arm.read_pose()
        plan = P.line_plan(T0[:3, 3], T0[:3, :3], P.grasp_point(MARKER) + [0, 0, P.APPROACH],
                           P.hand_down(T0[:3, :3]), P.TRAVEL_SPEED, min_t=2.0)
        sess = FakeSession(T0)
        reason, _ = run_pose_control(lambda: sess, plan, P.UP, 30.0, lambda: False, settle_s=0.3)
        self.assertEqual(reason, "done")
        X = np.array(sess.cmds)
        v = np.diff(X, axis=0) / 0.001
        self.assertLess(np.linalg.norm(X[0] - T0[:3, 3]), 1e-4)
        self.assertLess(np.linalg.norm(v, axis=1).max(), 0.3)
        self.assertLess(np.linalg.norm(v[-1]), 1e-3)
        self.assertTrue(np.allclose(sess.T[:3, 2], [0, 0, -1], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
