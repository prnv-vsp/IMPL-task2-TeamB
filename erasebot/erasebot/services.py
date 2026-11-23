"""Which implementation stands behind each contract. The one place to plug in the team's real parts.

Today everything is a fake (erasebot.fakes). When a part is ready, add its factory to the table below,
e.g. DETECTORS["wu"] = lambda: WuInkDetector(), and pick it in the UI. The UI never imports a part directly.

Objects live for the whole Streamlit server process (module globals survive reruns), so one camera and one
runner are shared by all browser tabs: there is only one robot.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

from .board import BoardGeometry
from .contracts import Camera, CameraFrame, ErasePlanner, GridCompressor, InkDetector, Runner

_lock = threading.RLock()
_world = None
_world_key = None
_cameras: dict[str, Camera] = {}
_runners: dict[str, Runner] = {}
_last_frame: dict[str, tuple[float, CameraFrame | None]] = {}


class NotAvailable(RuntimeError):
    """A part that is not integrated yet (or its hardware/library is missing)."""


# ---------------------------------------------------------------- the fake board (demo without hardware)
def world(board: BoardGeometry):
    """The simulated whiteboard behind the fake camera and fake runner. Recreated when the board size changes."""
    global _world, _world_key
    from .fakes import FakeBoardWorld
    key = (board.width_mm, board.height_mm, board.marker_size_mm)
    with _lock:
        if _world is None or _world_key != key:
            _world, _world_key = FakeBoardWorld(board), key
            _world.scribble()
            _cameras.pop("fake", None)
            _runners.pop("fake", None)
            _runners.pop("sim", None)          # the sim draws onto the simulated board too
        return _world


# ---------------------------------------------------------------- camera
def _realsense():
    try:
        from .vision.realsense import RealSenseCamera
    except ImportError as exc:
        raise NotAvailable(f"pyrealsense2 is missing ({exc}): pip install -r requirements.txt") from exc
    try:
        return RealSenseCamera()
    except RuntimeError as exc:       # not plugged in, or another program has it open
        raise NotAvailable(f"{exc} Close realsense-viewer or other camera programs.") from exc


CAMERAS = {"auto": "Auto: D435, else simulated", "realsense": "Intel RealSense D435", "fake": "Simulated camera"}
_AUTO_RETRY_S = 5.0            # auto: how often to try the D435 again while on the simulated camera
_auto_failed_at = 0.0


def camera(source: str, board: BoardGeometry) -> Camera:
    with _lock:
        if source == "fake":
            from .fakes import FakeCamera
            w = world(board)
            if "fake" not in _cameras:
                _cameras["fake"] = FakeCamera(w)
            return _cameras["fake"]
        if source == "realsense":
            if "realsense" not in _cameras:
                _cameras["realsense"] = _realsense()
            return _cameras["realsense"]
    raise NotAvailable(f"Unknown camera {source!r}.")


def frame(source: str, board: BoardGeometry, max_age_s: float = 0.15) -> CameraFrame | None:
    """The newest camera frame; several views in one page share it instead of reading the camera again.

    source "auto": the D435 if it works, else the simulated camera (frame.source says which). While on the
    simulated camera the D435 is tried again every few seconds, so plugging it in switches over by itself.
    """
    global _auto_failed_at
    if source == "auto":
        if time.time() - _auto_failed_at > _AUTO_RETRY_S:
            try:
                return frame("realsense", board, max_age_s)
            except NotAvailable:
                _auto_failed_at = time.time()
        return frame("fake", board, max_age_s)
    now = time.time()
    with _lock:
        stamp, f = _last_frame.get(source, (0.0, None))
        if f is not None and now - stamp < max_age_s:
            return f
        try:
            f = camera(source, board).read()
        except RuntimeError as exc:                     # camera lost (unplugged): drop it, retry next time
            cam = _cameras.pop(source, None)
            if cam is not None:
                cam.close()
            raise NotAvailable(str(exc)) from exc
        _last_frame[source] = (now, f)
        return f


# ---------------------------------------------------------------- ink detection, grid, planner
def _fake_detector():
    from .fakes import FakeInkDetector
    return FakeInkDetector()


def _fake_compressor():
    from .fakes import FakeGridCompressor
    return FakeGridCompressor()


def _fake_planner():
    from .fakes import FakePlanner
    return FakePlanner()


def _zhenghao_detector():
    from .vision.ink_grid import DarkInkDetector
    return DarkInkDetector()


def _zhenghao_compressor():
    from .vision.ink_grid import BoxGridCompressor
    return BoxGridCompressor()


class _RowSweepPlanner:
    """Zhenghao's row_sweeps as an ErasePlanner: one straight wipe per grid row that has ink, through its
    first to last occupied cell, rows alternating direction."""

    def plan(self, grid, board, eraser_width_mm, selection=None):
        from .drawing.strokes import Stroke, StrokeList
        from .vision.ink_grid import row_sweeps
        occ = grid.occupied if selection is None else grid.occupied & selection.astype(bool)
        strokes = [Stroke(points=[tuple(map(float, a)), tuple(map(float, b))] if not np.allclose(a, b)
                          else [tuple(map(float, a)), (float(a[0]) + 0.01, float(a[1]))],
                          tool="eraser", source=f"erase.{i}")
                   for i, (a, b) in enumerate(row_sweeps(grid, occ))]
        return StrokeList(board.width_mm, board.height_mm, None, strokes)


# name -> factory. The first one is the default.
DETECTORS = {"zhenghao": _zhenghao_detector, "fake": _fake_detector}
COMPRESSORS = {"zhenghao": _zhenghao_compressor, "fake": _fake_compressor}
PLANNERS = {"zhenghao rows": _RowSweepPlanner, "fake": _fake_planner}     # Kai: add his planner here


def detector(name: str = "fake") -> InkDetector:
    return DETECTORS[name]()


def compressor(name: str = "fake") -> GridCompressor:
    return COMPRESSORS[name]()


def planner(name: str = "fake") -> ErasePlanner:
    return PLANNERS[name]()


# ---------------------------------------------------------------- robot
BACKENDS = {"fake": "UI demo (no physics)", "sim": "MuJoCo simulation", "real": "Real FR3"}


def runner(backend: str, board: BoardGeometry) -> Runner:
    with _lock:
        if backend == "fake":
            from .fakes import FakeRunner
            w = world(board)
            if "fake" not in _runners:
                _runners["fake"] = FakeRunner(w)
            return _runners["fake"]
        if backend == "real" and os.environ.get("ERASEBOT_NO_ROBOT"):
            raise NotAvailable("The real robot is locked (ERASEBOT_NO_ROBOT is set, e.g. while the tests run).")
        if backend in ("sim", "real"):
            from .robot import link
            from .robot.runner import ImpedanceRunner
            try:
                link.core()
                link.sim_robot_class() if backend == "sim" else link.franka_robot_class()
            except link.LinkError as exc:
                raise NotAvailable(str(exc)) from exc
            if backend not in _runners:
                if backend == "real":                    # own process: the 1 kHz loop must not freeze the UI
                    from .robot.worker import ProcessRunner
                    _runners[backend] = ProcessRunner()
                else:
                    _runners[backend] = ImpedanceRunner(backend, world=world(board))
            return _runners[backend]
    raise NotAvailable(f"Unknown backend {backend!r}.")


def busy() -> str | None:
    """Name of the backend that is running a job right now, or None."""
    with _lock:
        for name, r in _runners.items():
            if r.status().running:
                return name
    return None
