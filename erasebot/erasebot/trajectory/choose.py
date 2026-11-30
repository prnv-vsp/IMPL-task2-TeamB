"""Erase path: two candidates, the faster one is used.

  rows : Zhenghao's row sweeps (vision/ink_grid.row_sweeps): one straight wipe per grid row with ink, through the
         gaps in that row, rows alternating; a lift between rows.
  kai  : Kai's shortest visiting order of the dirty cells (trajectory/erase_path.plan_erase_path, unchanged). The
         eraser stays on the board from a cell to the next while they are neighbours (8-neighbourhood: also a
         diagonal step); a farther jump lifts it.

"Faster" is not a rule of thumb: each candidate is turned into the real motion plan the robot drives
(robot.plans.strokes_plan, position control with smooth corners, the eraser's slower descent) and its duration is
compared. Lifting and landing (slow, a few seconds each) are what usually decides.

Every stroke OVERSHOOTS its first and last cell by `overshoot` (default half a cell: the pad centre reaches the
cell's edge), inside the board. Without it the wipe started and ended on the end cells' centres: the pad lands
there, the force needs a moment to build up, and the ink at the start of a stroke stayed (lab, 2026-11-30).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..drawing.strokes import Stroke, StrokeList


@dataclass
class Choice:
    name: str               # "rows" or "kai"
    strokes: list
    seconds: float


def _centre(grid, i, j):
    """Cell (column i, row j) -> its centre in board mm (UI frame), as row_sweeps."""
    c = grid.cell_mm
    return (float(grid.origin_mm[0] + (i + 0.5) * c), float(grid.origin_mm[1] + (j + 0.5) * c))


def _stroke(points, k, name, overshoot=0.0, bounds=None):
    if len(points) == 1:                                     # a single cell: wipe across it
        x, y = points[0]
        points = [(x - 1e-3, y), (x + 1e-3, y)]
    if overshoot > 0:
        points = _extend(points, overshoot, bounds)
    return Stroke(points=points, tool="eraser", source=f"erase.{name}.{k}")


def _extend(points, by, bounds=None):
    """Lengthen the first and the last segment by `by` mm (outwards along them), kept inside bounds
    (x0, y0, x1, y1)."""
    P = [np.asarray(p, float) for p in points]
    for end, nxt, idx in ((P[0], P[1], 0), (P[-1], P[-2], len(P) - 1)):
        d = end - nxt
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        q = end + d / L * by
        if bounds is not None:
            q = np.clip(q, [bounds[0], bounds[1]], [bounds[2], bounds[3]])
        P[idx] = q
    return [tuple(map(float, p)) for p in P]


def _overshoot(grid, overshoot):
    return 0.5 * grid.cell_mm if overshoot is None else float(overshoot)


def row_strokes(grid, occ, overshoot=None, bounds=None) -> list:
    from ..vision.ink_grid import row_sweeps
    o = _overshoot(grid, overshoot)
    return [_stroke([tuple(map(float, a)), tuple(map(float, b))] if not np.allclose(a, b)
                    else [tuple(map(float, a))], k, "rows", o, bounds)
            for k, (a, b) in enumerate(row_sweeps(grid, occ))]


def kai_strokes(grid, occ, overshoot=None, bounds=None) -> list:
    """Kai's cell order, split into strokes where two consecutive cells are not neighbours (there: lift)."""
    from .erase_path import plan_erase_path
    dirty = np.asarray(occ, bool).astype(int).tolist()        # dirty[j][i]: row j, column i (as occ)
    order = plan_erase_path(dirty)
    strokes, cur = [], []
    for k, (i, j) in enumerate(order):
        if cur and max(abs(i - order[k - 1][0]), abs(j - order[k - 1][1])) > 1:
            strokes.append(cur)
            cur = []
        cur.append(_centre(grid, i, j))
    if cur:
        strokes.append(cur)
    o = _overshoot(grid, overshoot)
    return [_stroke(_merge_straight(s), k, "kai", o, bounds) for k, s in enumerate(strokes)]


def _merge_straight(points):
    """Drop the middle points of straight runs (a full row of cells = one line, not a stop at every cell)."""
    if len(points) < 3:
        return points
    out = [points[0]]
    for a, b, c in zip(points, points[1:], points[2:]):
        d1, d2 = np.subtract(b, a), np.subtract(c, b)
        if abs(d1[0] * d2[1] - d1[1] * d2[0]) > 1e-9 or d1 @ d2 < 0:
            out.append(b)
    out.append(points[-1])
    return out


class _FlatBoard:
    """A flat board at z = 0 for the estimate (the duration does not depend on where the board is)."""
    normal = np.array([0.0, 0.0, 1.0])

    def to_base(self, u, v, h=0.0):
        return np.array([u, v, h], float)

    def tool_rotation(self, R_now):
        return np.diag([1.0, -1.0, -1.0])


def plan_seconds(strokes, geometry, motion: dict | None = None) -> float:
    """Duration of the robot's motion plan for these eraser strokes (position control, smooth corners)."""
    from ..robot.plans import MotionSettings, strokes_plan
    if not strokes:
        return 0.0
    m = motion or {}
    ms = MotionSettings(push_n=0.0, speed=float(m.get("speed_mm_s", 80.0)) / 1000,
                        travel=min(float(m.get("travel_mm_s", 250.0)) / 1000, 0.15),
                        lift=float(m.get("lift_mm", 12.0)) / 1000, depth=0.001, smooth=True)
    ms.vertical *= 0.5                                       # the eraser's slower descent (runner._eraser_descent)
    ms.approach_speed *= 0.5
    u, v = geometry.to_drawing(*strokes[0].points[0])
    start = np.array([float(u), float(v), 0.30])
    return float(strokes_plan(geometry, _FlatBoard(), strokes, start, np.diag([1.0, -1.0, -1.0]), ms).duration)


def choose(grid, geometry, occ=None, motion: dict | None = None) -> tuple[Choice, list[Choice]]:
    """Both candidates with their durations; the faster first."""
    occ = grid.occupied if occ is None else occ
    bounds = board_bounds(geometry)
    cands = []
    for name, make in (("rows", row_strokes), ("kai", kai_strokes)):
        s = make(grid, occ, bounds=bounds)
        cands.append(Choice(name, s, plan_seconds(s, geometry, motion)))
    cands.sort(key=lambda c: c.seconds)
    return cands[0], cands


def board_bounds(geometry):
    """Where the pad centre may go (UI mm): the board between the marker centres."""
    return (0.0, 0.0, float(geometry.width_mm), float(geometry.height_mm))


def as_stroke_list(geometry, strokes) -> StrokeList:
    return StrokeList(geometry.width_mm, geometry.height_mm, None, list(strokes))
