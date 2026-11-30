"""Interfaces between the team's parts. The UI only talks to these; each part has a fake in erasebot.fakes.

    camera ──CameraFrame──► InkDetector (Wu) ──InkMask (image px)──┐
                                                                   ▼
    rectify (Timo): ArUco ──► homography image px -> board mm ──► board_mask (board raster)
                                                                   ▼
                              GridCompressor (Wu) ──InkGrid (board cells)──► ErasePlanner (Kai)
                                                                               │ StrokeList (tool "eraser")
    SVG ──► drawing pipeline ──StrokeList (tool "pen")──────────────────────────┤
                                                                               ▼
                                                      Runner (Pranav's control: MuJoCo sim / FR3 via pylibfranka)

All board positions are in the UI frame (mm, origin top-left, y down), see erasebot.board.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from .board import BoardGeometry
from .drawing.strokes import StrokeList


# ---------------------------------------------------------------- data
@dataclass
class CameraFrame:
    image: np.ndarray                       # H x W x 3, uint8, RGB
    stamp: float                            # time.time() of the capture
    K: np.ndarray | None = None             # 3x3 intrinsics, if known
    dist: np.ndarray | None = None          # distortion coefficients, if known
    T_base_camera: np.ndarray | None = None  # 4x4 camera pose at capture (FK + hand-eye), if known
    source: str = ""


@dataclass
class InkMask:
    """Wu's output: True where there is ink, same size as the camera image."""
    mask: np.ndarray                        # H x W bool, image coordinates
    stamp: float = 0.0


@dataclass
class BoardView:
    """A camera image (and optionally a mask) rectified onto the board raster."""
    image: np.ndarray                       # h x w x 3 uint8 RGB, top-left = board (0, 0)
    px_per_mm: float
    H_img_to_board: np.ndarray              # 3x3: image px -> board mm
    markers_found: tuple[int, ...] = ()
    mask: np.ndarray | None = None          # h x w bool, ink on the board raster


@dataclass
class InkGrid:
    """Compressed ink map on the board: one cell = one eraser 'pixel' (cell diagonal < eraser width)."""
    occupied: np.ndarray                    # rows x cols bool, row 0 at the top (small y)
    cell_mm: float                          # square cell edge in mm
    origin_mm: tuple[float, float] = (0.0, 0.0)   # top-left corner of cell [0, 0] in the UI frame

    def cell_rect(self, r: int, c: int) -> tuple[float, float, float, float]:
        """x, y, w, h of a cell in mm."""
        return (self.origin_mm[0] + c * self.cell_mm, self.origin_mm[1] + r * self.cell_mm,
                self.cell_mm, self.cell_mm)

    @property
    def fraction(self) -> float:
        return float(self.occupied.mean()) if self.occupied.size else 0.0


@dataclass
class JobSettings:
    backend: str = "fake"                   # "fake", "sim" (MuJoCo), "real" (FR3)
    tool: str = "pen"                       # "pen" or "eraser"
    pen: str | None = None                  # pen id for drawing
    force_n: float = 1.0                    # push along the board normal while in contact (bring-up: ~1 N)
    speed_mm_s: float = 50.0                # in contact
    travel_mm_s: float = 150.0              # tool up
    lift_mm: float = 20.0                   # tool height between strokes
    robot_ip: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class Job:
    strokes: StrokeList
    board: BoardGeometry
    settings: JobSettings
    name: str = ""


@dataclass
class RunStatus:
    state: str = "idle"                     # idle, running, done, stopped, error
    progress: float = 0.0                   # 0..1
    message: str = ""
    stroke_index: int = 0
    tool_xy_mm: tuple[float, float] | None = None   # tool position on the board (UI frame), for live display
    tool_down: bool = False
    force_n: float | None = None
    log: list[str] = field(default_factory=list)
    forces: list[tuple[float, float]] = field(default_factory=list)   # (robot time s, force along the normal N)
    force_target: float | None = None       # N, the force the job aims for (eraser force control), for the plot
    force_stop: float | None = None         # N, the job's force stop, for the plot

    @property
    def running(self) -> bool:
        return self.state == "running"


# ---------------------------------------------------------------- parts
@runtime_checkable
class Camera(Protocol):
    def read(self) -> CameraFrame | None: ...
    def close(self) -> None: ...


@runtime_checkable
class InkDetector(Protocol):
    """Wu: camera image -> binary ink mask in image coordinates."""
    def detect(self, frame: CameraFrame) -> InkMask: ...


@runtime_checkable
class GridCompressor(Protocol):
    """Wu: board-raster mask -> coarse grid whose cell diagonal is a bit below the eraser width."""
    def compress(self, board_mask: np.ndarray, px_per_mm: float, eraser_width_mm: float) -> InkGrid: ...


@runtime_checkable
class ErasePlanner(Protocol):
    """Kai: occupied cells (optionally only the selected ones) -> eraser path on the board."""
    def plan(self, grid: InkGrid, board: BoardGeometry, eraser_width_mm: float,
             selection: np.ndarray | None = None) -> StrokeList: ...


@runtime_checkable
class Runner(Protocol):
    """Runs a Job in the background (Pranav's control loop for sim/real). Never blocks the UI."""
    def start(self, job: Job) -> None: ...
    def status(self) -> RunStatus: ...
    def stop(self) -> None: ...
