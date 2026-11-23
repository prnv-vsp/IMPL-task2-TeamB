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


def residual(before: Analysis, after: Analysis, selection: np.ndarray | None = None) -> float:
    """Share of the cells that had ink before (and were selected) that still have ink."""
    a, b = before.grid.occupied, after.grid.occupied
    if a.shape != b.shape:
        return float(b.mean())
    target = a if selection is None else (a & selection)
    n = int(target.sum())
    return float((target & b).sum() / n) if n else 0.0
