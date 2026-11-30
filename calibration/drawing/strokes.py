"""The stroke list: the contract between the SVG pipeline, the UI, the erase planner and the robot.

Conventions:
- Units are millimetres.
- Board coordinates (UI frame): origin at the board's top-left corner, x to the right, y down,
  the same as SVG. The board is the rectangle between the centres of the ArUco markers 3 (top-left),
  2 (top-right), 1 (bottom-right) and 0 (bottom-left). erasebot.board converts to the robot's
  drawing frame (origin marker 0, metres).
- One stroke = tool down, follow the points, tool up. tool is "pen" or "eraser".
- Pens: PENS lists the pens that exist. One pen for now; add entries to draw with more colours.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

# pen id -> display colour. Extend this (and the pen stand) for more colours.
PENS: dict[str, str] = {
    "black": "#1d1d1f",
}
DEFAULT_PEN = next(iter(PENS))
ERASER_COLOR = "#e0457b"           # how erase paths are shown in the UI
TOOLS = ("pen", "eraser")


@dataclass
class Placement:
    """Where the drawing sits on the board: its top-left corner and size, in mm."""
    x: float
    y: float
    width: float
    height: float


@dataclass
class Stroke:
    points: list[tuple[float, float]]
    svg_color: str = "#000000"     # colour in the SVG file
    marker: str = DEFAULT_PEN      # pen that draws it (ignored for the eraser)
    source: str = ""               # SVG element id, e.g. "3" or "3.1"; for erase paths e.g. "erase.4"
    tool: str = "pen"              # "pen" or "eraser"

    def length(self) -> float:
        return sum(math.dist(a, b) for a, b in zip(self.points, self.points[1:]))


@dataclass
class StrokeList:
    board_width: float
    board_height: float
    placement: Placement | None
    strokes: list[Stroke] = field(default_factory=list)
    units: str = "mm"
    origin: str = "board top-left, x right, y down (same as SVG)"

    def to_dict(self, decimals: int = 2) -> dict:
        d = asdict(self)
        for s in d["strokes"]:
            s["points"] = [[round(x, decimals), round(y, decimals)] for x, y in s["points"]]
        return d

    def to_json(self, decimals: int = 2) -> str:
        return json.dumps(self.to_dict(decimals))

    @property
    def length(self) -> float:
        return sum(s.length() for s in self.strokes)
