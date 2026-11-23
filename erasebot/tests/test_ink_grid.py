import unittest

import numpy as np

from erasebot.vision.ink_grid import BoxGridCompressor, row_sweeps

PPM = 2.0          # px per mm of the board raster


class BoxGridTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((600, 900), bool)              # 450 x 300 mm board

    def test_box_is_padded_evenly_to_whole_cells(self):
        self.mask[200:261, 300:441] = True                  # ink box 70 x 30.5 mm at x 150, y 100
        g = BoxGridCompressor(margin_mm=5).compress(self.mask, PPM, 35.0)
        self.assertEqual(g.cell_mm, 25.0)
        self.assertEqual(g.occupied.shape, (2, 3))          # 75 x 50 mm covers 70 x 30.5 mm
        x0, y0 = g.origin_mm
        self.assertAlmostEqual(150 - x0, x0 + 75 - 220.5, places=6)    # same padding left and right
        self.assertTrue(g.occupied.all())

    def test_one_pixel_marks_a_cell(self):
        self.mask[100:160, 100:300] = True                  # 100 x 30 mm -> 4 x 2 cells
        self.mask[100, 100] = True
        comp = BoxGridCompressor(margin_mm=5)
        g = comp.compress(self.mask, PPM, 35.0)
        left = np.zeros_like(self.mask)
        y = int(round((g.origin_mm[1] + 1.5 * g.cell_mm) * PPM))
        x = int(round((g.origin_mm[0] + 2.5 * g.cell_mm) * PPM))
        left[y, x] = True                                   # a single ink pixel left after wiping
        occ = comp.occupancy(left, PPM, g)
        self.assertEqual(int(occ.sum()), 1)
        self.assertTrue(occ[1, 2])

    def test_no_ink_no_grid(self):
        g = BoxGridCompressor().compress(self.mask, PPM, 35.0)
        self.assertEqual(g.occupied.size, 0)
        self.assertEqual(row_sweeps(g), [])

    def test_sweeps_span_first_to_last_cell_and_alternate(self):
        g = BoxGridCompressor().compress(np.ones((100, 300), bool), PPM, 35.0)   # 150 x 50 mm
        g.occupied[:] = False
        g.occupied[0, [1, 4]] = True                        # gap in between is wiped through
        g.occupied[1, 2] = True
        (a, b), (c, d) = row_sweeps(g)
        self.assertEqual((a[0], b[0]), (g.origin_mm[0] + 1.5 * 25, g.origin_mm[0] + 4.5 * 25))
        self.assertEqual(c, d)                              # single cell: press in place
        self.assertGreater(c[1], a[1])


if __name__ == "__main__":
    unittest.main()
