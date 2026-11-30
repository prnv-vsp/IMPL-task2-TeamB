"""Board geometry and the one conversion between the UI frame and the robot's drawing frame.

UI frame (everything in the app, StrokeList, InkGrid):
    mm, origin top-left = centre of ArUco marker 3, x right (towards marker 2), y down (towards marker 0).
Drawing frame (Pranav's control code, Yash's calibration, T_base_drawing):
    m, origin = centre of marker 0, u towards marker 1, v towards marker 3, z = board normal.

    3 ---- 2        UI:      (0,0) ----- (W,0)
    |      |                   |           |
    0 ---- 1                 (0,H) ----- (W,H)

So  u = x / 1000  and  v = (H - y) / 1000.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MARKER_IDS = (0, 1, 2, 3)


@dataclass
class BoardGeometry:
    width_mm: float = 450.0              # marker 0 -> marker 1 (centre to centre)
    height_mm: float = 300.0             # marker 0 -> marker 3
    margin_mm: float = 40.0              # keep tools this far from the edges (the markers sit at the corners)
    marker_size_mm: float = 50.0         # black square of the board markers
    T_base_drawing: np.ndarray | None = None   # 4x4 from a calibration, None if not calibrated
    T_base_drawing_eraser: np.ndarray | None = None   # the plane the eraser pad touched (touch calibration with
                                                      # the eraser); None: the eraser uses T_base_drawing too
    source: str = "default size"
    warnings: list[str] = field(default_factory=list)

    # ---------- UI <-> drawing frame ----------
    def to_drawing(self, x_mm, y_mm):
        """UI mm -> drawing frame (u, v) in metres. Works on scalars and numpy arrays."""
        return np.asarray(x_mm, float) / 1000.0, (self.height_mm - np.asarray(y_mm, float)) / 1000.0

    def from_drawing(self, u_m, v_m):
        """Drawing frame metres -> UI (x, y) in mm."""
        return np.asarray(u_m, float) * 1000.0, self.height_mm - np.asarray(v_m, float) * 1000.0

    def to_base(self, x_mm, y_mm, height_m=0.0) -> np.ndarray:
        """UI mm (+ height above the board in m) -> robot base frame, metres. Needs a calibration."""
        if self.T_base_drawing is None:
            raise ValueError("Board not calibrated: no T_base_drawing.")
        u, v = self.to_drawing(x_mm, y_mm)
        return self.T_base_drawing[:3, 3] + self.T_base_drawing[:3, :3] @ np.array([u, v, height_m], float)

    def from_base(self, p_base) -> tuple[float, float, float]:
        """Robot base frame point -> UI (x mm, y mm, height above board in m)."""
        if self.T_base_drawing is None:
            raise ValueError("Board not calibrated: no T_base_drawing.")
        R, t = self.T_base_drawing[:3, :3], self.T_base_drawing[:3, 3]
        u, v, h = R.T @ (np.asarray(p_base, float) - t)
        x, y = self.from_drawing(u, v)
        return float(x), float(y), float(h)

    # ---------- markers ----------
    def marker_centres_mm(self) -> dict[int, tuple[float, float]]:
        """Marker centres in the UI frame."""
        W, H = self.width_mm, self.height_mm
        return {0: (0.0, H), 1: (W, H), 2: (W, 0.0), 3: (0.0, 0.0)}

    def inside_margin(self, x_mm, y_mm) -> bool:
        m = self.margin_mm
        return m <= x_mm <= self.width_mm - m and m <= y_mm <= self.height_mm - m

    def plane_equations(self) -> tuple[str, str] | None:
        """The board plane in the robot base frame (metres), as in the calibration YAML: (n.p + d = 0, z = ax+by+c)."""
        if self.T_base_drawing is None:
            return None
        n = self.T_base_drawing[:3, 2]
        d = -float(n @ self.T_base_drawing[:3, 3])
        first = f"{n[0]:+.4f}·x {n[1]:+.4f}·y {n[2]:+.4f}·z {d:+.4f} = 0"
        if abs(n[2]) < 1e-6:
            return first, "board is vertical: no z = f(x, y) form"
        a, b, c = -n[0] / n[2], -n[1] / n[2], -d / n[2]
        return first, f"z = {a:+.5f}·x {b:+.5f}·y {c:+.4f}"

    @property
    def calibrated(self) -> bool:
        return self.T_base_drawing is not None

    # ---------- calibration file (Yash's / Pranav's YAML) ----------
    @classmethod
    def from_calibration(cls, path_or_text, margin_mm=40.0, marker_size_mm=50.0) -> "BoardGeometry":
        """Read a board calibration YAML: T_base_drawing and marker_centres_base {0..3: [x, y, z]}."""
        import yaml
        text = path_or_text
        source = "calibration"
        is_path = isinstance(path_or_text, Path) or (isinstance(path_or_text, str) and "\n" not in path_or_text
                                                     and len(path_or_text) < 4096 and Path(path_or_text).is_file())
        if is_path:
            source = str(path_or_text)
            text = Path(path_or_text).read_text()
        d = yaml.safe_load(text)
        if not isinstance(d, dict) or "T_base_drawing" not in d:
            raise ValueError("Not a board calibration: no T_base_drawing.")
        T = np.asarray(d["T_base_drawing"], float)
        R = T[:3, :3]
        if T.shape != (4, 4) or not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
            raise ValueError("T_base_drawing is not a proper rigid transform.")
        mc = d.get("marker_centres_base")
        if not mc or not all(k in mc or str(k) in mc for k in MARKER_IDS):
            raise ValueError("The calibration needs marker_centres_base for markers 0 to 3.")
        c = {k: np.asarray(mc[k] if k in mc else mc[str(k)], float) for k in MARKER_IDS}
        local = {k: R.T @ (p - T[:3, 3]) for k, p in c.items()}      # in the drawing frame
        width = 1000 * (local[1][0] + local[2][0] - local[0][0] - local[3][0]) / 2
        height = 1000 * (local[3][1] + local[2][1] - local[0][1] - local[1][1]) / 2
        warnings = []
        off = max(abs(local[k][2]) for k in MARKER_IDS) * 1000
        if off > 2.0 and "touch" not in d:          # after a touch calibration the camera markers may sit off it
            warnings.append(f"Markers are up to {off:.1f} mm off the fitted plane.")
        skew = abs(1000 * (local[1][0] - local[2][0])) + abs(1000 * (local[3][0] - local[0][0]))
        if skew > 5.0:
            warnings.append(f"The markers are not a rectangle ({skew:.0f} mm skew). The UI uses the mean size.")
        Te = np.asarray(d["T_base_drawing_eraser"], float) if d.get("T_base_drawing_eraser") is not None else None
        return cls(width_mm=round(width, 1), height_mm=round(height, 1), margin_mm=margin_mm,
                   marker_size_mm=marker_size_mm, T_base_drawing=T, source=source, warnings=warnings,
                   T_base_drawing_eraser=Te)

    def frame_for(self, tool: str) -> np.ndarray | None:
        """The drawing frame a tool works in: the eraser's own touched plane if there is one."""
        if tool == "eraser" and self.T_base_drawing_eraser is not None:
            return self.T_base_drawing_eraser
        return self.T_base_drawing


REACH_M = 0.80        # tool reach used for planning (FR3 ~0.855 m; Pranav's safety stops at 0.85 m from the base)


def reach_circle(g: BoardGeometry, reach_m: float = REACH_M, height_m: float = 0.03):
    """The reachable part of the board is a disc: the robot's reach sphere (around its base) cut by the plane
    `height_m` above the board. Returns (cx, cy, r) in UI mm, or None without a calibration / if out of reach."""
    if g.T_base_drawing is None:
        return None
    R, t = g.T_base_drawing[:3, :3], g.T_base_drawing[:3, 3]
    u, v, h = R.T @ (np.zeros(3) - t)                 # the robot base in the drawing frame (m)
    dz = h - height_m                                 # base height above the plane the tool moves in
    if abs(dz) >= reach_m:
        return None
    cx, cy = g.from_drawing(u, v)
    return float(cx), float(cy), float(np.sqrt(reach_m ** 2 - dz ** 2) * 1000)


def unreachable(g: BoardGeometry, x_mm, y_mm, reach_m: float = REACH_M) -> bool:
    c = reach_circle(g, reach_m)
    return c is not None and np.hypot(x_mm - c[0], y_mm - c[1]) > c[2]
