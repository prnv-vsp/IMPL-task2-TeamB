"""Ink detection ignores white reflections (glare) on the board, still finds the ink, and drops specks.
The old detector (closing without the cap) took the normal board BETWEEN reflections for ink."""
import os
os.environ.setdefault("ERASEBOT_NO_ROBOT", "1")
import unittest

import cv2
import numpy as np

from erasebot.vision.ink_grid import DarkInkDetector


def board(glare=True):
    g = np.full((400, 600), 185, np.uint8)
    g += np.linspace(0, 25, 600).astype(np.uint8)[None, :]             # uneven light, as on the lab board
    cv2.line(g, (100, 300), (250, 300), 40, 5)                          # a pen line
    cv2.circle(g, (450, 120), 25, 70, 4)                                # a drawn circle
    if glare:                                                           # white reflections 20 px apart: the
        cv2.ellipse(g, (250, 200), (45, 25), 0, 0, 360, 255, -1)        # closing fills the normal board
        cv2.ellipse(g, (360, 200), (45, 25), 0, 0, 360, 255, -1)        # between them with their brightness
        cv2.rectangle(g, (180, 240), (420, 250), 255, -1)
        g = cv2.GaussianBlur(g, (0, 0), 2)
    return g


class InkDetectorTests(unittest.TestCase):
    def test_reflection_is_not_ink(self):
        ink = DarkInkDetector().ink(board())
        ring = np.zeros_like(ink)
        cv2.ellipse(ring, (300, 200), (130, 60), 0, 0, 360, 1, -1)       # the reflection and 40 px around it
        self.assertEqual(int(ink[ring.astype(bool)].sum()), 0)

    def test_old_detector_took_the_reflection_halo_for_ink(self):
        g = board()
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        old = (cv2.morphologyEx(g, cv2.MORPH_CLOSE, k).astype(np.int16) - g) > 50
        ring = np.zeros(g.shape, np.uint8)
        cv2.ellipse(ring, (300, 200), (130, 60), 0, 0, 360, 1, -1)
        self.assertGreater(int(old[ring.astype(bool)].sum()), 100)      # the problem this fixes

    def test_ink_is_still_found(self):
        for glare in (True, False):
            ink = DarkInkDetector().ink(board(glare))
            self.assertGreater(ink[296:305, 110:240].mean(), 0.6)        # the line
            self.assertGreater(ink[90:150, 420:480].sum(), 200)          # the circle

    def test_specks_are_dropped(self):
        g = board(glare=False)
        g[50, 50] = g[52, 300] = 20                                      # single dark pixels
        ink = DarkInkDetector().ink(g)
        self.assertFalse(ink[50, 50] or ink[52, 300])


if __name__ == "__main__":
    unittest.main()
