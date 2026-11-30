"""Erase mode "Pad the ink": the ink is grown by pad_mm before the grid; ink close to a cell edge then also marks the
neighbour cell; off (0 mm) the grid is as before."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")
import unittest

import numpy as np

from erasebot.vision.ink_grid import BoxGridCompressor


def mask():
    m = np.zeros((300, 400), bool)            # 1 px per mm
    m[100:160, 100:200] = True                 # a 100 x 60 mm ink area
    return m


class PaddingTests(unittest.TestCase):
    def test_no_padding_is_the_old_grid(self):
        a = BoxGridCompressor().compress(mask(), 1.0, 35.0)
        b = BoxGridCompressor(pad_mm=0.0).compress(mask(), 1.0, 35.0)
        self.assertEqual(a.occupied.shape, b.occupied.shape)
        self.assertTrue((a.occupied == b.occupied).all())

    def test_padding_grows_the_ink_before_the_cells(self):
        c = BoxGridCompressor(pad_mm=5.0)
        grown = c.padded(mask(), 1.0)
        self.assertTrue(grown[100, 96] and grown[95, 150] and not grown[100, 93])    # 5 mm around, not more
        g0 = BoxGridCompressor().compress(mask(), 1.0, 35.0)
        g1 = c.compress(mask(), 1.0, 35.0)
        self.assertGreaterEqual(g1.occupied.sum(), g0.occupied.sum())
        x0 = g1.origin_mm[0]
        self.assertLessEqual(x0, 95.0)                                     # the grid covers the padded ink

    def test_ink_near_a_cell_edge_marks_the_neighbour(self):
        c = BoxGridCompressor(cell_mm=25.0)
        g = c.compress(mask(), 1.0, 35.0)                                  # the grid without padding
        m = np.zeros_like(mask())
        ox, oy = g.origin_mm
        x_edge = int(ox + 25)                                              # a vertical cell edge
        m[int(oy) + 10:int(oy) + 15, x_edge - 2] = True                    # ink 2 mm left of it
        without = BoxGridCompressor(cell_mm=25.0).occupancy(m, 1.0, g)
        with_pad = BoxGridCompressor(cell_mm=25.0, pad_mm=5.0).occupancy(
            BoxGridCompressor(pad_mm=5.0).padded(m, 1.0), 1.0, g)
        self.assertEqual(int(without.sum()), 1)
        self.assertEqual(int(with_pad.sum()), 2)                           # the cell across the edge too


if __name__ == "__main__":
    unittest.main()
