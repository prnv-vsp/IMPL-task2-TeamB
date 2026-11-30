"""Erase loop: after a run on the robot the check photo decides: clean -> stop; ink left -> re-plan and start the
next run; stops at 'Rounds at most' and when a round removed nothing more; a stopped run ends the loop."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import types
import unittest
from unittest import mock

from erasebot.ui import erase_page, state


class Session(dict):
    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


def session(cells_left, rest, rnd=1, prev=None):
    ss = Session(state.DEFAULTS)
    ss.log, ss.msg = [], None
    ss.erase_loop, ss.run_backend, ss.run_name = True, "real", "Erase (robot)"
    ss.erase_after = types.SimpleNamespace(cells=cells_left)
    ss.erase_rest, ss.erase_round, ss.erase_loop_prev_cells = rest, rnd, prev
    return ss


def fake_rest(ss):                                         # _erase_rest: next round, a plan with strokes
    ss.erase_round += 1
    ss.erase_path = types.SimpleNamespace(strokes=[1, 2])


class EraseLoopTests(unittest.TestCase):
    def run_next(self, ss):
        with mock.patch.object(erase_page, "_erase_rest", fake_rest), \
                mock.patch.object(erase_page.widgets, "start_job") as start, \
                mock.patch.object(erase_page, "_erase_settings", lambda ss, b: "settings"):
            erase_page._next_round(ss)
        return start

    def test_ink_left_starts_the_next_round(self):
        ss = session(cells_left=4, rest=0.3)
        start = self.run_next(ss)
        start.assert_called_once()
        self.assertEqual(start.call_args[0][3], "Erase (robot), round 2")
        self.assertEqual(ss.erase_loop_prev_cells, 4)

    def test_clean_stops(self):
        ss = session(cells_left=0, rest=0.0, rnd=2)
        self.run_next(ss).assert_not_called()
        self.assertEqual(ss.msg[0], "success")

    def test_round_limit_stops(self):
        ss = session(cells_left=2, rest=0.1, rnd=3)                 # max_rounds 3
        self.run_next(ss).assert_not_called()
        self.assertIn("Rounds at most", ss.msg[1])

    def test_no_progress_stops(self):
        ss = session(cells_left=5, rest=0.5, rnd=2, prev=5)
        self.run_next(ss).assert_not_called()
        self.assertIn("removed nothing", ss.msg[1])

    def test_after_run_checks_and_loops_only_after_a_finished_robot_run(self):
        ss = session(cells_left=4, rest=0.3)
        with mock.patch.object(erase_page, "_check") as check, \
                mock.patch.object(erase_page, "_next_round") as nxt, mock.patch("time.sleep"):
            erase_page._after_run(ss)(types.SimpleNamespace(state="done"))
            check.assert_called_once()
            nxt.assert_called_once()
            erase_page._after_run(ss)(types.SimpleNamespace(state="stopped"))
            self.assertEqual(nxt.call_count, 1)                        # a stopped run ends the loop
            ss.erase_loop = False
            erase_page._after_run(ss)(types.SimpleNamespace(state="done"))
            self.assertEqual(nxt.call_count, 1)                        # loop off: only the check


if __name__ == "__main__":
    unittest.main()
