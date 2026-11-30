"""After erasing, back to the home pose (Runner._home_after / _move_home) against a stand-in robot: the arm ends at
the home pose on a smooth path; not after a stop, not with the switch off, not for the pen."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import sys
import types
import unittest
from unittest import mock

import numpy as np

from erasebot.robot import home
from erasebot.robot.runner import ImpedanceRunner


class _Dur:
    def to_sec(self):
        return 0.001


class FakeArm:
    def __init__(self, q):
        self.q, self.cmds = np.asarray(q, float), []

    def read_once(self):
        return types.SimpleNamespace(q=self.q.tolist())

    def set_joint_impedance(self, k):
        pass

    def start_joint_position_control(self, mode):
        arm = self

        class Ctrl:
            def readOnce(self):
                return types.SimpleNamespace(q=arm.q.tolist()), _Dur()

            def writeOnce(self, cmd):
                arm.q = np.asarray(cmd.q, float)
                arm.cmds.append(arm.q.copy())
        return Ctrl()


def fake_plf():
    m = types.ModuleType("pylibfranka")

    class JointPositions:
        def __init__(self, q):
            self.q, self.motion_finished = q, False
    m.JointPositions = JointPositions
    m.ControllerMode = types.SimpleNamespace(JointImpedance=0)
    return m


class HomeAfterTests(unittest.TestCase):
    def setUp(self):
        self.q_home = home.q_rad(home.load()["q_deg"])
        self.arm = FakeArm(self.q_home + np.radians([10, -8, 5, 12, -6, 9, 4]))
        self.job = types.SimpleNamespace(settings=types.SimpleNamespace(extra={"home_after": True}))
        self.r = ImpedanceRunner("real")

    def run_home_after(self, tool="eraser", reason="done"):
        with mock.patch.dict(sys.modules, {"pylibfranka": fake_plf()}):
            return self.r._home_after(self.job, self.arm, tool, reason)

    def test_eraser_goes_home_smoothly(self):
        self.assertEqual(self.run_home_after(), "done")
        self.assertTrue(np.allclose(self.arm.q, self.q_home, atol=1e-6))
        Q = np.array(self.arm.cmds)
        dq = np.diff(Q, axis=0) / 0.001
        self.assertLess(np.abs(dq).max(), 0.5)                 # rad/s
        self.assertLess(np.abs(dq[0]).max(), 1e-2)             # starts at rest
        self.assertTrue(any("back to the home pose" in line for line in self.r.status().log))

    def test_not_after_a_stop_not_switched_off_not_for_the_pen(self):
        q0 = self.arm.q.copy()
        self.assertEqual(self.run_home_after(reason="stopped by the user"), "stopped by the user")
        self.job.settings.extra["home_after"] = False
        self.assertEqual(self.run_home_after(), "done")
        self.job.settings.extra["home_after"] = True
        self.assertEqual(self.run_home_after(tool="pen"), "done")
        self.assertTrue(np.allclose(self.arm.q, q0))


if __name__ == "__main__":
    unittest.main()
