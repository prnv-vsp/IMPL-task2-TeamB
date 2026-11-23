"""Measure the board (marker 0 -> 1 and 0 -> 3, centre to centre) with the camera alone.

Each board marker's pose comes from solvePnP (known marker size + the camera intrinsics), so its centre is a 3D
point in the camera frame. A plane through the 4 centres, then the distances in that plane:
    width  = mean(|0 -> 1|, |3 -> 2|),   height = mean(|0 -> 3|, |1 -> 2|)
No robot pose needed. Accuracy: a few mm at ~0.5 m with 50 mm markers (the marker size must be right: it scales
everything).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..board import MARKER_IDS
from .rectify import detect_markers, layout_problem


@dataclass
class BoardSize:
    width_mm: float
    height_mm: float
    edges_mm: dict                 # "01", "32", "03", "12" -> length
    skew_mm: float                 # how far the 4 centres are from a rectangle (opposite edges differ)
    frames: int


def marker_centres_3d(corners: dict, marker_size_mm: float, K, dist=None) -> dict[int, np.ndarray]:
    s = marker_size_mm / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)      # TL, TR, BR, BL (mm)
    out = {}
    for i, c in corners.items():
        ok, _, tvec = cv2.solvePnP(obj, np.asarray(c, float).reshape(4, 2), np.asarray(K, float),
                                   None if dist is None else np.asarray(dist, float), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out[i] = tvec.ravel()
    return out


@dataclass
class Plane:
    n: np.ndarray                  # unit normal, pointing towards the camera (camera frame)
    d: float                       # n . p + d = 0, p in mm (camera frame)
    residuals_mm: dict             # marker id -> signed distance of its centre from the plane
    tilt_deg: float                # angle between the plane normal and the camera's viewing axis

    def equation(self, unit="mm") -> str:
        n, d = self.n, self.d / (1000.0 if unit == "m" else 1.0)
        return f"{n[0]:+.4f}·x {n[1]:+.4f}·y {n[2]:+.4f}·z {d:+.1f} = 0" if unit == "mm" else \
            f"{n[0]:+.4f}·x {n[1]:+.4f}·y {n[2]:+.4f}·z {d:+.4f} = 0"


def plane(P: dict[int, np.ndarray]) -> Plane:
    """Least-squares plane through the marker centres (camera frame, mm)."""
    ids = sorted(P)
    X = np.array([P[i] for i in ids])
    c = X.mean(axis=0)
    n = np.linalg.svd(X - c)[2][-1]
    if n[2] > 0:                                            # camera looks along +z: the normal faces it
        n = -n
    d = -float(n @ c)
    tilt = float(np.degrees(np.arccos(np.clip(-n[2], -1, 1))))
    return Plane(n, d, {i: float(n @ P[i] + d) for i in ids}, tilt)


def plane_from_frame(frame, marker_size_mm: float) -> Plane | None:
    """The board plane in the camera frame from one image (D435 intrinsics, all 4 markers), else None."""
    if frame is None or frame.K is None:
        return None
    m = detect_markers(frame.image)
    if len(m) < 4 or layout_problem(m):
        return None
    P = marker_centres_3d(m, marker_size_mm, frame.K, frame.dist)
    return plane(P) if len(P) == 4 else None


def _edges(P: dict[int, np.ndarray]) -> dict[str, float]:
    X = np.array([P[i] for i in MARKER_IDS])
    c = X.mean(axis=0)
    n = np.linalg.svd(X - c)[2][-1]                         # plane normal
    Q = {i: P[i] - ((P[i] - c) @ n) * n for i in MARKER_IDS}  # centres projected into the plane
    d = lambda a, b: float(np.linalg.norm(Q[a] - Q[b]))
    return {"01": d(0, 1), "32": d(3, 2), "03": d(0, 3), "12": d(1, 2)}


def measure(frames, marker_size_mm: float) -> BoardSize:
    """frames: CameraFrames with intrinsics, all 4 board markers in view, the camera held still."""
    rows = []
    for f in frames:
        if f is None or f.K is None:
            continue
        m = detect_markers(f.image)
        if len(m) < 4 or layout_problem(m):
            continue
        P = marker_centres_3d(m, marker_size_mm, f.K, f.dist)
        if len(P) == 4:
            rows.append(_edges(P))
    if not rows:
        raise ValueError("Need camera frames with intrinsics (the D435) and all 4 board markers in the agreed layout.")
    e = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    return BoardSize(width_mm=(e["01"] + e["32"]) / 2, height_mm=(e["03"] + e["12"]) / 2, edges_mm=e,
                     skew_mm=max(abs(e["01"] - e["32"]), abs(e["03"] - e["12"])), frames=len(rows))
