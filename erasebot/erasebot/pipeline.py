"""The erase pipeline without UI: camera frame -> ink on the board -> grid -> eraser path.

Each step calls a contract (erasebot.contracts), so the team's real parts drop in via erasebot.services.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .board import BoardGeometry
from .contracts import BoardView, CameraFrame, ErasePlanner, GridCompressor, InkDetector, InkGrid
from .drawing.strokes import StrokeList


@dataclass
class Analysis:
    frame: CameraFrame
    view: BoardView               # rectified photo + ink mask on the board raster
    grid: InkGrid
    ink_fraction: float           # share of the usable board area covered with ink

    @property
    def cells(self) -> int:
        return int(self.grid.occupied.sum())


class PipelineError(RuntimeError):
    """A user-facing reason why the board could not be analysed."""


def analyse(frame: CameraFrame, board: BoardGeometry, detector: InkDetector, compressor: GridCompressor,
            eraser_mm: float, px_per_mm: float = 2.0) -> Analysis:
    from .vision.rectify import detect_markers, layout_problem, marker_regions_mm, rectify
    problem = layout_problem(detect_markers(frame.image))
    if problem:
        raise PipelineError(problem)
    ink = detector.detect(frame)
    view = rectify(frame, board, px_per_mm=px_per_mm, mask=ink.mask)
    if view is None:
        raise PipelineError("Board markers not found: need at least 2 of the 4 ArUco markers in view.")
    mask = np.array(view.mask, dtype=bool) if view.mask is not None else np.zeros(view.image.shape[:2], bool)
    for x0, y0, x1, y1 in marker_regions_mm(board):       # the markers are not ink
        mask[int(y0 * px_per_mm):int(np.ceil(y1 * px_per_mm)), int(x0 * px_per_mm):int(np.ceil(x1 * px_per_mm))] = False
    view.mask = mask
    grid = compressor.compress(mask, px_per_mm, eraser_mm)
    return Analysis(frame, view, grid, float(mask.mean()) if mask.size else 0.0)


def plan(analysis: Analysis, board: BoardGeometry, planner: ErasePlanner, eraser_mm: float,
         selection: np.ndarray | None = None) -> StrokeList:
    path = planner.plan(analysis.grid, board, eraser_mm, selection=selection)
    for s in path.strokes:
        s.tool = "eraser"
    return path


def occupancy_on(grid: InkGrid, board_mask: np.ndarray, px_per_mm: float, min_pixels: int = 1) -> np.ndarray:
    """Which cells of `grid` hold ink in `board_mask` (e.g. the photo after wiping, on the grid from before)."""
    import cv2
    rows, cols = grid.occupied.shape
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), bool)
    h, w = board_mask.shape
    step = grid.cell_mm * px_per_mm
    xs = np.clip(np.round(grid.origin_mm[0] * px_per_mm + np.arange(cols + 1) * step).astype(int), 0, w)
    ys = np.clip(np.round(grid.origin_mm[1] * px_per_mm + np.arange(rows + 1) * step).astype(int), 0, h)
    ii = cv2.integral(board_mask.astype(np.uint8)).astype(np.int64)
    sums = (ii[np.ix_(ys[1:], xs[1:])] - ii[np.ix_(ys[:-1], xs[1:])]
            - ii[np.ix_(ys[1:], xs[:-1])] + ii[np.ix_(ys[:-1], xs[:-1])])
    return sums >= min_pixels


def residual(before: Analysis, after: Analysis, selection: np.ndarray | None = None) -> float:
    """Share of the cells that had ink before (and were selected) that still have ink.

    The photo after wiping is evaluated on the grid from before: a grid fitted to the ink (Zhenghao's) changes
    its size once ink is gone, so the two grids cannot be compared cell by cell."""
    a = before.grid.occupied
    target = a if selection is None else (a & selection)
    n = int(target.sum())
    if n == 0:
        return 0.0
    b = occupancy_on(before.grid, after.view.mask, after.view.px_per_mm)
    return float((target & b).sum() / n)
