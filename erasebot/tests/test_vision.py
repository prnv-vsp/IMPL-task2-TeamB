import time
import unittest

import cv2
import numpy as np

from erasebot.board import BoardGeometry
from erasebot.contracts import (Camera, ErasePlanner, GridCompressor, InkDetector, Job, JobSettings, Runner)
from erasebot.fakes import (FakeBoardWorld, FakeCamera, FakeGridCompressor, FakeInkDetector, FakePlanner,
                            FakeRunner)
from erasebot.vision.rectify import detect_markers, homography, marker_regions_mm, rectify
from erasebot.vision.render import grid_rects, mask_to_png_data_uri

CALIB = """
marker_centres_base: {0: [0.15, -0.55, -0.01], 1: [0.6, -0.55, -0.01], 2: [0.6, -0.25, -0.01], 3: [0.15, -0.25, -0.01]}
T_base_drawing: [[1,0,0,0.15],[0,1,0,-0.55],[0,0,1,-0.01],[0,0,0,1]]
"""
EW = 40.0


def wait_for(runner, state, timeout=5.0):
    t = time.time()
    while time.time() - t < timeout and runner.status().state != state:
        time.sleep(0.02)
    return runner.status()


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.board = BoardGeometry()
        cls.world = FakeBoardWorld(cls.board)
        cls.world.scribble()
        cls.cam = FakeCamera(cls.world)
        cls.frame = cls.cam.read()

    def test_protocols(self):
        self.assertIsInstance(self.cam, Camera)
        self.assertIsInstance(FakeInkDetector(), InkDetector)
        self.assertIsInstance(FakeGridCompressor(), GridCompressor)
        self.assertIsInstance(FakePlanner(), ErasePlanner)
        self.assertIsInstance(FakeRunner(), Runner)

    def test_markers_and_homography(self):
        markers = detect_markers(self.frame.image)
        self.assertEqual(set(markers), {0, 1, 2, 3})
        H = homography(markers, self.board)
        for i, (x, y) in self.board.marker_centres_mm().items():
            p = H @ np.append(markers[i].mean(axis=0), 1.0)
            self.assertLess(np.hypot(p[0] / p[2] - x, p[1] / p[2] - y), 1.5)
        self.assertIsNone(homography({0: markers[0]}, self.board))

    def test_rectify_and_ink(self):
        mask = FakeInkDetector().detect(self.frame)
        view = rectify(self.frame, self.board, 2.0, mask=mask.mask)
        self.assertEqual(view.image.shape[:2], (600, 900))
        self.assertEqual(view.mask.shape, (600, 900))
        self.assertEqual(view.markers_found, (0, 1, 2, 3))
        truth = self.world.ink.copy()
        got = view.mask.copy()
        for x0, y0, x1, y1 in marker_regions_mm(self.board):
            sl = (slice(int(y0 * 2), int(y1 * 2)), slice(int(x0 * 2), int(x1 * 2)))
            truth[sl] = False
            got[sl] = False
        iou = (truth & got).sum() / (truth | got).sum()
        self.assertGreater(iou, 0.6, iou)

    def test_render(self):
        uri = mask_to_png_data_uri(np.eye(4, dtype=bool))
        self.assertTrue(uri.startswith("data:image/png;base64,"))
        grid = FakeGridCompressor().compress(self.world.ink, 2.0, EW)
        rects = grid_rects(grid)
        self.assertEqual(len(rects), int(grid.occupied.sum()))
        self.assertEqual(grid_rects(grid, np.zeros_like(grid.occupied)), [])

    def test_grid_and_planner(self):
        grid = FakeGridCompressor().compress(self.world.ink, 2.0, EW)
        self.assertLess(grid.cell_mm * 2 ** 0.5, EW)
        self.assertTrue(grid.occupied.any())
        plan = FakePlanner().plan(grid, self.board, EW)
        self.assertTrue(plan.strokes)
        self.assertTrue(all(s.tool == "eraser" for s in plan.strokes))
        for r, c in np.argwhere(grid.occupied):
            x, y, w, h = grid.cell_rect(int(r), int(c))
            cx, cy = x + w / 2, y + h / 2
            near = any(abs(s.points[0][1] - cy) < 1e-6 and
                       min(s.points[0][0], s.points[-1][0]) - w / 2 <= cx <= max(s.points[0][0], s.points[-1][0]) + w / 2
                       for s in plan.strokes)
            self.assertTrue(near, (r, c))
        none = FakePlanner().plan(grid, self.board, EW, selection=np.zeros_like(grid.occupied))
        self.assertEqual(none.strokes, [])

    def test_runner_erases(self):
        world = FakeBoardWorld(self.board)
        world.scribble()
        grid = FakeGridCompressor().compress(world.ink, 2.0, EW)
        plan = FakePlanner().plan(grid, self.board, EW)
        job = Job(plan, self.board, JobSettings(tool="eraser", extra={"eraser_width_mm": EW}))
        runner = FakeRunner(world, time_scale=200)
        runner.start(job)
        with self.assertRaises(RuntimeError):
            runner.start(job)
        st = wait_for(runner, "done")
        self.assertEqual(st.state, "done", st)
        self.assertEqual(st.progress, 1.0)
        remaining = sum(world.ink[int(y * 2):int((y + h) * 2), int(x * 2):int((x + w) * 2)].sum()
                        for x, y, w, h in grid_rects(grid))
        self.assertLess(remaining, 0.01 * self.world.ink.sum())

    def test_runner_stop(self):
        world = FakeBoardWorld(self.board)
        world.scribble()
        grid = FakeGridCompressor().compress(world.ink, 2.0, EW)
        plan = FakePlanner().plan(grid, self.board, EW)
        runner = FakeRunner(world, time_scale=1)
        runner.start(Job(plan, self.board, JobSettings(tool="eraser", extra={"eraser_width_mm": EW})))
        time.sleep(0.2)
        self.assertEqual(runner.status().state, "running")
        runner.stop()
        time.sleep(0.2)
        st = runner.status()
        self.assertEqual(st.state, "stopped")
        self.assertLess(st.progress, 1.0)

    def test_board_geometry(self):
        b = BoardGeometry()
        u, v = b.to_drawing(120.0, 70.0)
        x, y = b.from_drawing(u, v)
        self.assertAlmostEqual(float(x), 120.0)
        self.assertAlmostEqual(float(y), 70.0)
        g = BoardGeometry.from_calibration(CALIB)
        self.assertAlmostEqual(g.width_mm, 450.0)
        self.assertAlmostEqual(g.height_mm, 300.0)
        np.testing.assert_allclose(g.to_base(0, 300), [0.15, -0.55, -0.01], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
