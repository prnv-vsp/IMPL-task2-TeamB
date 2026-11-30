"""Erase path: the faster of the row sweeps and Kai's order (by the real motion plan's duration); Kai's order is
split where it jumps (a lift); every ink cell is wiped."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")      # tests never start a job on the real robot
import unittest

import numpy as np

from erasebot import services
from erasebot.board import BoardGeometry
from erasebot.contracts import InkGrid
from erasebot.trajectory.choose import choose, kai_strokes, plan_seconds, row_strokes

G = BoardGeometry(width_mm=386, height_mm=306)


def grid(rows):
    return InkGrid(occupied=np.array(rows, bool), cell_mm=25.0, origin_mm=(40.0, 40.0))


def covered(grid_, strokes):
    """Every ink cell centre lies on a stroke (within 1 mm)."""
    pts = []
    for s in strokes:
        P = np.array(s.points, float)
        for a, b in zip(P[:-1], P[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 1.0))
            pts += list(a + (b - a) * t for t in np.linspace(0, 1, n))
    pts = np.array(pts)
    for j, i in zip(*np.nonzero(grid_.occupied)):
        c = np.array([40.0 + (i + 0.5) * 25, 40.0 + (j + 0.5) * 25])
        if np.min(np.linalg.norm(pts - c, axis=1)) > 1.0:
            return False
    return True


class ChoosePathTests(unittest.TestCase):
    def test_picks_the_faster_and_covers_every_cell(self):
        for rows in ([[1] * 10 for _ in range(4)],
                     [[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]],
                     [[1 if i == j else 0 for i in range(8)] for j in range(8)]):
            g = grid(rows)
            best, cands = choose(g, G)
            self.assertEqual(best.seconds, min(c.seconds for c in cands))
            for c in cands:
                self.assertTrue(covered(g, c.strokes), c.name)
                self.assertAlmostEqual(c.seconds, plan_seconds(c.strokes, G), places=6)

    def test_dense_ink_kai_keeps_contact_rows_lift(self):
        g = grid([[1] * 10 for _ in range(4)])
        self.assertEqual(len(kai_strokes(g, g.occupied)), 1)              # one stroke: no lift
        self.assertEqual(len(row_strokes(g, g.occupied)), 4)              # a lift between rows
        best, _ = choose(g, G)
        self.assertEqual(best.name, "kai")

    def test_kai_lifts_for_a_jump(self):
        g = grid([[1, 0, 0, 0, 0, 1]])                                    # 5 cells apart: two strokes
        self.assertEqual(len(kai_strokes(g, g.occupied)), 2)

    def test_strokes_overshoot_the_end_cells_inside_the_board(self):
        g = grid([[0, 1, 1, 1, 0, 0]])                               # cells 1..3 of row 0
        for make in (row_strokes, kai_strokes):
            s = make(g, g.occupied, bounds=(0, 0, 386, 306))[0]
            xs = [p[0] for p in s.points]
            self.assertAlmostEqual(min(xs), 40 + 1 * 25, places=6)  # left edge of the first cell (centre - 12.5)
            self.assertAlmostEqual(max(xs), 40 + 4 * 25, places=6)  # right edge of the last cell
        g = grid([[1, 0, 0]])                                         # a cell at the board's left edge
        s = row_strokes(InkGrid(occupied=np.array([[1]], bool), cell_mm=25.0, origin_mm=(-10.0, 40.0)),
                        np.array([[1]], bool), bounds=(0, 0, 386, 306))[0]
        self.assertGreaterEqual(min(p[0] for p in s.points), 0.0)      # kept on the board

    def test_auto_planner_in_the_ui(self):
        p = services.planner("auto (fastest)")
        g = grid([[1] * 6, [1] * 6])
        path = p.plan(g, G, 35.0)
        self.assertTrue(path.strokes)
        self.assertIn("Fastest", p.note)
        self.assertEqual(list(services.PLANNERS)[0], "auto (fastest)")


if __name__ == "__main__":
    unittest.main()
