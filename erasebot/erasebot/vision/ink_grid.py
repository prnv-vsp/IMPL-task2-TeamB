"""Ink detection and the eraser grid (the InkDetector / GridCompressor contracts).

    photo ──DarkInkDetector──► ink mask (image px) ──rectify──► ink mask on the board raster
          ──BoxGridCompressor──► InkGrid: the ink's bounding box, tiled with eraser-sized cells
                                 (padded evenly to whole cells), cell = 1 if it holds any ink pixel
          ──row_sweeps──► pad-centre lines: per row from the first to the last occupied cell

Cells are axis-aligned with the board, so the eraser must keep its edges parallel to the board axes.
Cell edge = eraser contact width - 2 x position margin: a pad that lands up to `margin_mm` off
the cell centre still covers the whole cell.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..contracts import CameraFrame, InkGrid, InkMask
from .rectify import detect_markers


class DarkInkDetector:
    """Black ink on a white board: pixels clearly darker than the local board brightness.

    The local brightness comes from a morphological closing (fills thin dark strokes), so uneven lighting does not
    matter. Only the area inside the 4 marker centres counts; the markers are cut out.

    White reflections (glare) are handled: the closing spreads a reflection's brightness ~background_px around it,
    and the normal board next to it then read as "darker than the background" = ink (whole rows of cells on the lab
    board, 2026-11-30). So, in grey:
      1. the board level = the `level_pct` percentile of the board's grey inside the markers; everything brighter
         (reflections) is clipped to it before the closing;
      2. ink must also be darker than that level by `abs_contrast` (not only darker than its neighbourhood);
      3. specks under `min_blob_px` pixels (glare edges, noise) are dropped.
    """

    def __init__(self, contrast: int = 50, background_px: int = 31, marker_scale: float = 1.25,
                 level_pct: float = 75.0, abs_contrast: int = 40, min_blob_px: int = 15):
        self.contrast, self.background_px, self.marker_scale = contrast, background_px, marker_scale
        self.level_pct, self.abs_contrast, self.min_blob_px = level_pct, abs_contrast, min_blob_px

    def detect(self, frame: CameraFrame) -> InkMask:
        img = frame.image
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        markers = detect_markers(img)
        if len(markers) < 4:
            return InkMask(np.zeros(gray.shape, bool), frame.stamp)
        keep = np.zeros(gray.shape, np.uint8)
        centres = np.array([m.mean(axis=0) for m in markers.values()], np.float32)
        cv2.fillConvexPoly(keep, cv2.convexHull(centres).astype(np.int32), 1)
        for m in markers.values():
            c = m.mean(axis=0)
            cv2.fillConvexPoly(keep, np.round(c + (m - c) * self.marker_scale).astype(np.int32), 0)
        keep = keep.astype(bool)
        return InkMask(self.ink(gray, keep), frame.stamp)

    def ink(self, gray: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
        """Ink pixels of a grey image (only inside `keep`, if given)."""
        area = gray[keep] if keep is not None and keep.any() else gray.ravel()
        level = float(np.percentile(area, self.level_pct))           # the white board, not its reflections
        capped = np.minimum(gray, np.uint8(min(level, 255)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.background_px, self.background_px))
        background = cv2.morphologyEx(capped, cv2.MORPH_CLOSE, k)
        ink = ((background.astype(np.int16) - gray) > self.contrast) & (gray < level - self.abs_contrast)
        if keep is not None:
            ink &= keep
        if self.min_blob_px > 1 and ink.any():
            n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
            big = np.zeros(n, bool)
            big[1:] = stats[1:, cv2.CC_STAT_AREA] >= self.min_blob_px
            ink = big[lab]
        return ink


class BoxGridCompressor:
    """Bounding box of the ink -> whole eraser cells around it -> 1 where a cell holds ink."""

    def __init__(self, margin_mm: float = 5.0, min_pixels: int = 1, cell_mm: float | None = None,
                 pad_mm: float = 0.0):
        self.margin_mm, self.min_pixels, self.fixed_cell_mm = margin_mm, min_pixels, cell_mm
        self.pad_mm = pad_mm          # grow the ink by this much before the grid: ink at a cell edge also marks
                                      # the neighbour cell (Erase mode: "Pad the ink")

    def padded(self, board_mask: np.ndarray, px_per_mm: float) -> np.ndarray:
        """The ink mask grown by pad_mm (a disc), or as it is."""
        r = int(round(self.pad_mm * px_per_mm))
        if r <= 0 or not board_mask.any():
            return board_mask
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(board_mask.astype(np.uint8), k).astype(bool)

    def cell_size(self, eraser_width_mm: float) -> float:
        return self.fixed_cell_mm or eraser_width_mm - 2 * self.margin_mm

    def compress(self, board_mask: np.ndarray, px_per_mm: float, eraser_width_mm: float) -> InkGrid:
        cell = self.cell_size(eraser_width_mm)
        if cell <= 0:
            raise ValueError(f"Eraser {eraser_width_mm} mm is too narrow for a {self.margin_mm} mm margin.")
        board_mask = self.padded(board_mask, px_per_mm)
        bbox = ink_bbox_mm(board_mask, px_per_mm)
        if bbox is None:
            return InkGrid(np.zeros((0, 0), bool), cell, (0.0, 0.0))
        x0, y0, x1, y1 = bbox
        h_mm, w_mm = board_mask.shape[0] / px_per_mm, board_mask.shape[1] / px_per_mm
        origin, shape = [], []
        for lo, hi, size in ((x0, x1, w_mm), (y0, y1, h_mm)):
            n = max(1, math.ceil((hi - lo) / cell - 1e-9))             # whole cells over the box
            o = (lo + hi) / 2 - n * cell / 2                           # padding split evenly
            if n * cell <= size:                                       # keep it on the board
                o = min(max(o, 0.0), size - n * cell)
            origin.append(o)
            shape.append(n)
        grid = InkGrid(np.zeros((shape[1], shape[0]), bool), cell, (origin[0], origin[1]))
        grid.occupied = self.occupancy(board_mask, px_per_mm, grid)
        return grid

    def occupancy(self, board_mask: np.ndarray, px_per_mm: float, grid: InkGrid) -> np.ndarray:
        """1 per cell of `grid` that holds >= min_pixels ink pixels of `board_mask`.
        Use it with the first grid to check what is left after wiping."""
        rows, cols = grid.occupied.shape
        h, w = board_mask.shape
        ox, oy = grid.origin_mm[0] * px_per_mm, grid.origin_mm[1] * px_per_mm
        step = grid.cell_mm * px_per_mm
        xs = np.clip(np.round(ox + np.arange(cols + 1) * step).astype(int), 0, w)
        ys = np.clip(np.round(oy + np.arange(rows + 1) * step).astype(int), 0, h)
        ii = cv2.integral(board_mask.astype(np.uint8)).astype(np.int64)
        sums = (ii[np.ix_(ys[1:], xs[1:])] - ii[np.ix_(ys[:-1], xs[1:])]
                - ii[np.ix_(ys[1:], xs[:-1])] + ii[np.ix_(ys[:-1], xs[:-1])])
        return sums >= self.min_pixels


def ink_bbox_mm(board_mask: np.ndarray, px_per_mm: float):
    """(x0, y0, x1, y1) of the ink on the board raster in mm (UI frame), or None without ink."""
    ys, xs = np.nonzero(board_mask)
    if xs.size == 0:
        return None
    return xs.min() / px_per_mm, ys.min() / px_per_mm, (xs.max() + 1) / px_per_mm, (ys.max() + 1) / px_per_mm


def row_sweeps(grid: InkGrid, occupied: np.ndarray | None = None):
    """Pad-centre lines in board mm (UI frame): one per row that has ink, from the centre of its first
    to the centre of its last occupied cell (empty cells in between are wiped through, no lift);
    rows alternate direction. Returns [((x0, y), (x1, y)), ...] in wiping order."""
    occ = grid.occupied if occupied is None else occupied
    ox, oy, c = grid.origin_mm[0], grid.origin_mm[1], grid.cell_mm
    sweeps, flip = [], False
    for r in range(occ.shape[0]):
        cols = np.flatnonzero(occ[r])
        if cols.size == 0:
            continue
        y = oy + (r + 0.5) * c
        a, b = (ox + (cols[0] + 0.5) * c, y), (ox + (cols[-1] + 0.5) * c, y)
        sweeps.append((b, a) if flip else (a, b))
        flip = not flip
    return sweeps


def draw_grid(board_image: np.ndarray, board_mask: np.ndarray, px_per_mm: float, grid: InkGrid,
              sweeps=None, occupied: np.ndarray | None = None, title: str = "", scale: float = 1.5) -> np.ndarray:
    """Rectified board with: ink (red), ink bounding box (blue), the padded grid, cells = 1 (green),
    pad-centre sweeps (orange arrows), each cell's 0/1, and a title bar."""
    s = px_per_mm * scale
    size = (round(board_image.shape[1] * scale), round(board_image.shape[0] * scale))
    out = cv2.resize(board_image, size, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(board_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    occ = grid.occupied if occupied is None else occupied
    rows, cols = occ.shape
    ox, oy, c = grid.origin_mm[0], grid.origin_mm[1], grid.cell_mm
    p = lambda x, y: (int(round(x * s)), int(round(y * s)))     # noqa: E731
    shade = out.copy()
    for r, cc in zip(*np.nonzero(occ)):
        cv2.rectangle(shade, p(ox + cc * c, oy + r * c), p(ox + (cc + 1) * c, oy + (r + 1) * c), (90, 210, 90), -1)
    shade[mask] = (225, 40, 40)
    out = cv2.addWeighted(shade, 0.55, out, 0.45, 0)
    for k in range(cols + 1):
        cv2.line(out, p(ox + k * c, oy), p(ox + k * c, oy + rows * c), (70, 70, 70), 1)
    for k in range(rows + 1):
        cv2.line(out, p(ox, oy + k * c), p(ox + cols * c, oy + k * c), (70, 70, 70), 1)
    bbox = ink_bbox_mm(board_mask, px_per_mm)
    if bbox is not None:
        cv2.rectangle(out, p(bbox[0], bbox[1]), p(bbox[2], bbox[3]), (30, 80, 230), 2)
    for a, b in sweeps or []:
        if np.allclose(a, b):
            cv2.circle(out, p(*a), 5, (255, 140, 0), -1)
        else:
            cv2.arrowedLine(out, p(*a), p(*b), (255, 140, 0), 2, cv2.LINE_AA, tipLength=0.03)
    for r in range(rows):                                       # 0/1 label in each cell's corner
        for cc in range(cols):
            x, y = p(ox + cc * c, oy + r * c)
            cv2.rectangle(out, (x + 2, y + 2), (x + 15, y + 17), (255, 255, 255), -1)
            cv2.putText(out, str(int(occ[r, cc])), (x + 4, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 120, 0) if occ[r, cc] else (150, 150, 150), 1 + int(occ[r, cc]), cv2.LINE_AA)
    bar = np.full((36, out.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(bar, "red ink  blue box  green = 1  orange = pad path", (bar.shape[1] - 470, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    return np.vstack([bar, out])
