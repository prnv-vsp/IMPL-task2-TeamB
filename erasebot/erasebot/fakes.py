"""In-memory fakes of every part (camera, ink detector, grid compressor, planner, runner).

They satisfy the Protocols in erasebot.contracts, so the UI works without hardware and teammates can
swap in real implementations one by one. Everything is deterministic given a seed.
"""
from __future__ import annotations

import dataclasses
import math
import threading
import time

import cv2
import numpy as np

from .board import BoardGeometry
from .contracts import (CameraFrame, InkGrid, InkMask, Job, RunStatus)
from .drawing.strokes import Stroke, StrokeList
from .vision.rectify import detect_markers

WORLD_PPM = 2.0          # px per mm of the world's ink raster


# ---------------------------------------------------------------- world
class FakeBoardWorld:
    """A whiteboard with ink on it: a bool raster in board mm (origin top-left) at 2 px/mm."""

    def __init__(self, board: BoardGeometry | None = None):
        self.board = board or BoardGeometry()
        self.px_per_mm = WORLD_PPM
        self._lock = threading.Lock()
        self.ink = np.zeros((round(self.board.height_mm * WORLD_PPM), round(self.board.width_mm * WORLD_PPM)), bool)

    def snapshot(self) -> np.ndarray:
        with self._lock:
            return self.ink.copy()

    def _px(self, pts) -> np.ndarray:
        return np.round(np.asarray(pts, float) * self.px_per_mm).astype(np.int32).reshape(-1, 1, 2)

    def draw_strokes(self, strokelist: StrokeList, pen_width_mm: float = 2.5) -> None:
        t = max(1, round(pen_width_mm * self.px_per_mm))
        with self._lock:
            img = self.ink.view(np.uint8)
            for s in strokelist.strokes:
                if len(s.points) == 1:
                    cv2.circle(img, tuple(self._px(s.points)[0, 0]), t // 2, 1, -1)
                elif len(s.points) > 1:
                    cv2.polylines(img, [self._px(s.points)], False, 1, t)

    def _clear(self, x: float, y: float, w: float) -> None:
        half = w / 2 * self.px_per_mm
        x0, x1 = max(0, round(x * self.px_per_mm - half)), round(x * self.px_per_mm + half)
        y0, y1 = max(0, round(y * self.px_per_mm - half)), round(y * self.px_per_mm + half)
        self.ink[y0:y1, x0:x1] = False

    def erase_at(self, x_mm: float, y_mm: float, eraser_width_mm: float) -> None:
        """Clear a square of the eraser width centred at (x, y)."""
        with self._lock:
            self._clear(x_mm, y_mm, eraser_width_mm)

    def erase_path(self, points, eraser_width_mm: float) -> None:
        """Sweep the square eraser along a polyline."""
        pts = np.asarray(points, float).reshape(-1, 2)
        step = max(eraser_width_mm / 4, 0.1)
        with self._lock:
            self._clear(*pts[0], eraser_width_mm)
            for a, b in zip(pts[:-1], pts[1:]):
                n = max(1, math.ceil(math.dist(a, b) / step))
                for t in np.linspace(0, 1, n + 1)[1:]:
                    self._clear(*(a + (b - a) * t), eraser_width_mm)

    def erase_strokes(self, strokelist: StrokeList, eraser_width_mm: float) -> None:
        for s in strokelist.strokes:
            if s.points:
                self.erase_path(s.points, eraser_width_mm)

    def clear(self) -> None:
        with self._lock:
            self.ink[:] = False

    def scribble(self, seed: int = 0) -> None:
        """Example ink: the letters "IMPL" plus a few separate doodles."""
        rng = np.random.default_rng(seed)
        W, H, ppm = self.board.width_mm, self.board.height_mm, self.px_per_mm
        with self._lock:
            img = self.ink.view(np.uint8)
            font, th = cv2.FONT_HERSHEY_SIMPLEX, round(3.5 * ppm)
            (tw, tht), _ = cv2.getTextSize("IMPL", font, 1.0, th)
            scale = 0.55 * W * ppm / tw
            (tw, tht), _ = cv2.getTextSize("IMPL", font, scale, th)
            org = (round(0.5 * W * ppm - tw / 2), round(0.42 * H * ppm + tht / 2))
            cv2.putText(img, "IMPL", org, font, scale, 1, th)
            # doodles in the lower area: a circle, a zigzag
            cx, cy = (0.25 + 0.05 * rng.random()) * W, 0.8 * H
            cv2.circle(img, (round(cx * ppm), round(cy * ppm)), round(0.05 * H * ppm), 1, round(2.5 * ppm))
            xs = np.linspace(0.55 * W, 0.8 * W, 6)
            ys = [(0.74 if i % 2 else 0.86) * H for i in range(6)]
            cv2.polylines(img, [self._px(list(zip(xs, ys)))], False, 1, round(2.5 * ppm))


# ---------------------------------------------------------------- camera
class FakeCamera:
    """Renders the world as a camera would see it: board with 4 ArUco markers, perspective, noise."""
    CPPM = 3.0               # px per mm of the flat board canvas before the perspective warp
    EXTRA_MM = 60.0          # white board extends this far beyond the marker centres

    def __init__(self, world: FakeBoardWorld, size: tuple[int, int] = (1280, 720), seed: int = 0):
        self.world, self.size = world, size
        self._rng = np.random.default_rng(seed)
        w, h = size
        cw, ch = self._canvas_size()
        # canvas corners -> image: mild rotation / tilt, board fills most of the frame
        dst = np.float32([(0.18 * w, 0.07 * h), (0.80 * w, 0.11 * h), (0.77 * w, 0.93 * h), (0.22 * w, 0.89 * h)])
        src = np.float32([(0, 0), (cw, 0), (cw, ch), (0, ch)])
        self.H_canvas_to_image = cv2.getPerspectiveTransform(src, dst)

    def _canvas_size(self) -> tuple[int, int]:
        b = self.world.board
        return round((b.width_mm + 2 * self.EXTRA_MM) * self.CPPM), round((b.height_mm + 2 * self.EXTRA_MM) * self.CPPM)

    def _canvas(self) -> np.ndarray:
        b, c, e = self.world.board, self.CPPM, self.EXTRA_MM
        cw, ch = self._canvas_size()
        canvas = np.empty((ch, cw, 3), np.uint8)
        canvas[:] = (235, 236, 232)
        ink = self.world.snapshot().astype(np.uint8)
        ink = cv2.resize(ink, (round(b.width_mm * c), round(b.height_mm * c)), interpolation=cv2.INTER_NEAREST)
        o = round(e * c)
        region = canvas[o:o + ink.shape[0], o:o + ink.shape[1]]
        region[ink.astype(bool)] = (35, 35, 40)
        dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        side = round(b.marker_size_mm * c)
        quiet = round(10 * c)
        for i, (mx, my) in b.marker_centres_mm().items():
            px, py = round((mx + e) * c), round((my + e) * c)
            x0, y0 = px - side // 2, py - side // 2
            canvas[y0 - quiet:y0 + side + quiet, x0 - quiet:x0 + side + quiet] = 255
            m = cv2.aruco.generateImageMarker(dic, i, side)
            canvas[y0:y0 + side, x0:x0 + side] = m[:, :, None]
        return cv2.GaussianBlur(canvas, (0, 0), 1.0)

    def read(self) -> CameraFrame | None:
        w, h = self.size
        img = cv2.warpPerspective(self._canvas(), self.H_canvas_to_image, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(112, 108, 102))
        grad = np.linspace(0.93, 1.05, w)[None, :, None] * np.linspace(1.03, 0.96, h)[:, None, None]
        out = img * grad + self._rng.normal(0, 2.5, img.shape)
        return CameraFrame(np.clip(out, 0, 255).astype(np.uint8), time.time(), source="Simulated camera")

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- ink detector
class FakeInkDetector:
    """Dark pixels on the bright board, minus the markers and everything outside the marker rectangle."""

    def detect(self, frame: CameraFrame) -> InkMask:
        img = frame.image
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        ink = (bg.astype(np.int16) - gray) > 55
        markers = detect_markers(img)
        if len(markers) < 4:
            return InkMask(np.zeros(gray.shape, bool), frame.stamp)
        keep = np.zeros(gray.shape, np.uint8)
        centres = np.array([m.mean(axis=0) for m in markers.values()], np.float32)
        cv2.fillConvexPoly(keep, cv2.convexHull(centres).astype(np.int32), 1)
        for m in markers.values():
            c = m.mean(axis=0)
            quad = np.round(c + (m - c) * 1.25).astype(np.int32)
            cv2.fillConvexPoly(keep, quad, 0)
        return InkMask(ink & keep.astype(bool), frame.stamp)


# ---------------------------------------------------------------- grid compressor
class FakeGridCompressor:
    """Block max-pooling: a cell is occupied if >= 1 % of its pixels (at least 2) are ink."""

    def compress(self, board_mask: np.ndarray, px_per_mm: float, eraser_width_mm: float) -> InkGrid:
        cell_mm = 0.95 * eraser_width_mm / math.sqrt(2)
        cell_px = cell_mm * px_per_mm
        h, w = board_mask.shape
        rows, cols = math.ceil(h / cell_px), math.ceil(w / cell_px)
        ys = np.clip(np.round(np.arange(rows + 1) * cell_px).astype(int), 0, h)
        xs = np.clip(np.round(np.arange(cols + 1) * cell_px).astype(int), 0, w)
        ii = cv2.integral(board_mask.astype(np.uint8)).astype(np.int64)
        sums = ii[np.ix_(ys[1:], xs[1:])] - ii[np.ix_(ys[:-1], xs[1:])] - ii[np.ix_(ys[1:], xs[:-1])] + ii[np.ix_(ys[:-1], xs[:-1])]
        area = np.outer(np.diff(ys), np.diff(xs))
        occupied = (sums >= np.maximum(2, 0.01 * area)) & (area > 0)
        return InkGrid(occupied=occupied, cell_mm=cell_mm, origin_mm=(0.0, 0.0))


# ---------------------------------------------------------------- planner
class FakePlanner:
    """Boustrophedon: one horizontal stroke per run of occupied cells, rows alternate direction."""

    def plan(self, grid: InkGrid, board: BoardGeometry, eraser_width_mm: float,
             selection: np.ndarray | None = None) -> StrokeList:
        occ = grid.occupied if selection is None else grid.occupied & selection.astype(bool)
        ox, oy, cell = grid.origin_mm[0], grid.origin_mm[1], grid.cell_mm
        strokes: list[Stroke] = []
        flip = False
        for r in range(occ.shape[0]):
            padded = np.concatenate([[0], occ[r].astype(np.int8), [0]])
            d = np.diff(padded)
            runs = list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))     # [c0, c1) column runs
            if not runs:
                continue
            y = oy + (r + 0.5) * cell
            segs = [((ox + c0 * cell, y), (ox + c1 * cell, y)) for c0, c1 in runs]
            if flip:
                segs = [(b, a) for a, b in reversed(segs)]
            for a, b in segs:
                strokes.append(Stroke([a, b], tool="eraser", source=f"erase.{len(strokes)}"))
            flip = not flip
        return StrokeList(board.width_mm, board.height_mm, None, strokes)


# ---------------------------------------------------------------- runner
class FakeRunner:
    """Walks along the strokes in a background thread, optionally drawing/erasing in a FakeBoardWorld."""
    TICK_S = 0.03

    def __init__(self, world: FakeBoardWorld | None = None, time_scale: float = 5.0):
        self.world, self.time_scale = world, time_scale
        self._lock = threading.Lock()
        self._status = RunStatus()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, job: Job) -> None:
        with self._lock:
            if self._status.state == "running":
                raise RuntimeError("A job is already running.")
            self._status = RunStatus(state="running", log=[f"start {job.name or 'job'}"])
            self._stop = stop = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(job, stop), daemon=True)
            self._thread.start()

    def status(self) -> RunStatus:
        with self._lock:
            return dataclasses.replace(self._status, log=list(self._status.log))

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._status.state == "running":
                self._status.state, self._status.tool_down, self._status.force_n = "stopped", False, None
                self._status.message = "stopped"
                self._status.log.append("stopped")

    def _update(self, stop: threading.Event, **kw) -> bool:
        """Apply changes to the status unless this run was stopped. Returns False if stopped."""
        with self._lock:
            if stop.is_set():
                return False
            log = kw.pop("log", None)
            for k, v in kw.items():
                setattr(self._status, k, v)
            if log:
                self._status.log.append(log)
            return True

    @staticmethod
    def _segments(strokes: list[Stroke], speed: float, travel: float):
        """(stroke idx, a, b, tool down, speed, last segment of its stroke)."""
        segs, cur = [], None
        for i, s in enumerate(strokes):
            p = [tuple(map(float, q)) for q in s.points]
            if cur is not None and math.dist(cur, p[0]) > 0:
                segs.append((i, cur, p[0], False, travel, False))
            pairs = list(zip(p[:-1], p[1:])) or [(p[0], p[0])]
            segs += [(i, a, b, True, speed, k == len(pairs) - 1) for k, (a, b) in enumerate(pairs)]
            cur = p[-1]
        return segs

    def _run(self, job: Job, stop: threading.Event) -> None:
        try:
            st = job.settings
            strokes = [s for s in job.strokes.strokes if s.points]
            segs = self._segments(strokes, st.speed_mm_s * self.time_scale, st.travel_mm_s * self.time_scale)
            total = sum(math.dist(a, b) for _, a, b, *_ in segs) or 1.0
            ew = float(st.extra.get("eraser_width_mm", 40))
            pen_w = float(st.extra.get("pen_width_mm", 2.5))
            t0 = last = time.monotonic()
            k, along, done_len, pos, logged = 0, 0.0, 0.0, None, -1
            while k < len(segs):
                time.sleep(self.TICK_S)
                now = time.monotonic()
                budget, last = now - last, now
                while budget > 0 and k < len(segs):
                    i, a, b, down, speed, end = segs[k]
                    L = math.dist(a, b)
                    if pos is None:
                        pos = a
                    if i != logged:
                        logged = i
                        self._update(stop, log=f"stroke {i + 1}/{len(strokes)}")
                    need = (L - along) / speed
                    frac = 1.0 if need <= budget else (along + speed * budget) / L
                    new = (a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac)
                    if down and self.world is not None and strokes[i].tool == "eraser":
                        self.world.erase_path([pos, new], ew)
                    pos = new
                    if frac >= 1.0:
                        budget -= need
                        done_len += L
                        along, k = 0.0, k + 1
                        if end and self.world is not None and strokes[i].tool == "pen":
                            self.world.draw_strokes(StrokeList(job.board.width_mm, job.board.height_mm, None,
                                                               [strokes[i]]), pen_w)
                    else:
                        along, budget = frac * L, 0.0
                cur_i = segs[min(k, len(segs) - 1)][0]
                seg_down = segs[min(k, len(segs) - 1)][3] and k < len(segs)
                prog = min(1.0, (done_len + along) / total)
                if not self._update(stop, progress=prog, stroke_index=cur_i, tool_xy_mm=pos, tool_down=seg_down,
                                    force_n=st.force_n if seg_down else None):
                    return
            self._update(stop, state="done", progress=1.0, tool_down=False, force_n=None,
                         message=f"done in {time.monotonic() - t0:.1f} s", log="done")
        except Exception as e:      # keep the UI alive, show the error
            self._update(stop, state="error", message=str(e), tool_down=False, log=f"error: {e}")
