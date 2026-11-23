"""The whole UI with the fakes: every mode renders, and the erase flow runs end to end."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import time
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def button(at, label):
    return next(b for b in at.button if b.label == label)


def stop_all():
    from erasebot import services
    for r in list(services._runners.values()):
        r.stop()
    end = time.time() + 5
    while services.busy() and time.time() < end:
        time.sleep(0.05)


class AppTests(unittest.TestCase):
    def setUp(self):
        stop_all()
        self.addCleanup(stop_all)

    def new(self):
        at = AppTest.from_file(APP, default_timeout=30)
        at.session_state["camera_source"] = "fake"      # tests never use the real D435
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_every_mode_renders(self):
        at = self.new()
        for mode in ("Drawing", "Erase", "Board", "Station", "Robot"):
            with self.subTest(mode=mode):
                at.session_state["mode"] = mode
                at.run()
                self.assertFalse(at.exception, at.exception)

    def test_drawing_samples_and_demo_run(self):
        at = self.new()
        at.session_state["sim_backend"] = "fake"
        for label in at.selectbox(key="sample").options:
            at.selectbox(key="sample").select(label).run()
            self.assertFalse(at.exception, f"{label}: {at.exception}")
        button(at, "Simulate").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.session_state["run_backend"], "fake")

    def test_simulate_starts_mujoco(self):
        from erasebot.robot import link
        try:
            link.sim_robot_class()
        except link.LinkError as exc:
            self.skipTest(str(exc))
        at = self.new()
        self.assertEqual(at.session_state["sim_backend"], "sim")
        button(at, "Simulate").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.session_state["run_backend"], "sim")

    def test_real_robot_without_pylibfranka_warns(self):
        at = self.new()
        at.checkbox(key="safe_draw").check().run()
        button(at, "Draw on the robot").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(at.warning or at.error)

    def test_erase_flow_with_fakes(self):
        at = self.new()
        at.session_state["mode"] = "Erase"
        at.session_state["sim_backend"] = "fake"
        at.run()
        button(at, "1 · Look at the board").click().run()
        self.assertFalse(at.exception, at.exception)
        before = at.session_state["erase_before"]
        self.assertGreater(before.cells, 0)
        self.assertTrue(at.session_state["erase_path"].strokes)
        button(at, "3 · Simulate").click().run()
        from erasebot import services
        end = time.time() + 60
        while services.busy() and time.time() < end:
            time.sleep(0.2)
        self.assertIsNone(services.busy(), "demo erase did not finish")
        button(at, "4 · Check").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertLess(at.session_state["erase_rest"], 0.2)


    def test_station_methods(self):
        at = self.new()
        at.session_state["mode"] = "Station"
        at.run()
        for method in ("teach", "stand_marker", "pen_marker"):
            with self.subTest(method=method):
                at.session_state["stand_method"] = method
                at.run()
                self.assertFalse(at.exception, at.exception)
        button(at, "Locate pen with the camera").click().run()        # fake camera: no pose -> a clear message
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(at.warning, "expected a warning about the missing camera pose")


if __name__ == "__main__":
    unittest.main()
