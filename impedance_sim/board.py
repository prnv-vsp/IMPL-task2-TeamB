"""The board frame, shared by the camera calibration (Yash, ArUco) and the
manual 4-point calibration. Both write the same YAML format:

    T_base_drawing: 4x4   origin = corner 0, x -> corner 1, z = board normal
    marker_centres_base: {0..3: [x, y, z]}   (manual: the 4 touched points)
    plane_normal_form: {n, d}   n . p + d = 0
    residuals_mm, stamp, ...

Everything downstream only needs T_base_drawing.
"""
import time
from pathlib import Path

import numpy as np


class Board:
    def __init__(self, T_base_drawing, corners=None, source="?"):
        T = np.asarray(T_base_drawing, dtype=float)
        R = T[:3, :3]
        if T.shape != (4, 4) or not np.allclose(R.T @ R, np.eye(3), atol=1e-3) \
                or np.linalg.det(R) < 0:
            raise ValueError("T_base_drawing is not a proper 4x4 rigid transform")
        self.T = T
        self.R = R
        self.origin = T[:3, 3]
        self.normal = R[:, 2]
        self.corners = None if corners is None else np.asarray(corners, float)
        self.source = source

    # board (u, v, height) <-> base frame
    def to_base(self, u, v, h=0.0):
        return self.origin + self.R @ np.array([u, v, h], dtype=float)

    def to_board(self, p_base):
        return self.R.T @ (np.asarray(p_base, float) - self.origin)

    def height(self, p_base):
        return float(self.normal @ (np.asarray(p_base, float) - self.origin))

    def tool_rotation(self, R_now):
        """Target tool orientation: tool z points INTO the board (-normal),
        tool x keeps the current heading as much as possible."""
        z = -self.normal
        x = R_now[:, 0] - (R_now[:, 0] @ z) * z
        if np.linalg.norm(x) < 1e-3:                       # current x along normal
            x = self.R[:, 0]
        x /= np.linalg.norm(x)
        return np.column_stack([x, np.cross(z, x), z])

    def warnings(self):
        w = []
        if self.normal[2] < 0.9:
            w.append(f"board normal {np.round(self.normal, 3)} is tilted "
                     f"{np.degrees(np.arccos(np.clip(self.normal[2], -1, 1))):.1f} deg from vertical")
        return w

    @staticmethod
    def load(path):
        import yaml
        d = yaml.safe_load(Path(path).read_text())
        if "T_base_drawing" not in d:
            raise KeyError(f"{path}: no T_base_drawing (not a board calibration file?)")
        corners = None
        if "marker_centres_base" in d:
            mc = d["marker_centres_base"]
            corners = [mc[k] for k in sorted(mc, key=int)]
        b = Board(d["T_base_drawing"], corners, source=str(path))
        b.residuals_mm = d.get("residuals_mm")
        b.stamp = d.get("stamp")
        b.method = d.get("method", "camera (ArUco)")
        return b


def fit_plane(points):
    """Least-squares plane through N >= 3 points. Returns (unit normal n, d)
    with n . p + d = 0, and per-point distances (m)."""
    P = np.asarray(points, float)
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c)
    n = Vt[-1]
    d = -n @ c
    return n, d, (P @ n + d)


def frame_from_corners(corners, normal):
    """Drawing frame: origin corner 0, x towards corner 1 (in-plane), z = normal."""
    p0, p1 = corners[0], corners[1]
    z = normal / np.linalg.norm(normal)
    x = (p1 - p0) - ((p1 - p0) @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    # put the origin ON the fitted plane, under corner 0
    T[:3, 3] = p0
    return T


def save_yaml(path, corners, n, d, residuals, T, method, extra=None):
    import yaml
    n = np.asarray(n, float)
    a, b, c = -n[0] / n[2], -n[1] / n[2], -d / n[2]          # z = a x + b y + c
    out = {
        "marker_centres_base": {i: [float(v) for v in p] for i, p in enumerate(corners)},
        "plane_normal_form": {"n": [float(v) for v in n], "d": float(d),
                              "equation": "n . p + d = 0", "method": method},
        "plane": {"a": float(a), "b": float(b), "c": float(c), "equation": "z = a*x + b*y + c"},
        "residuals_mm": [float(r * 1e3) for r in residuals],
        "T_base_drawing": [[float(v) for v in row] for row in T],
        "method": method,
        "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        out.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)


def compare(a: "Board", b: "Board", u_range, v_range):
    """How different are two calibrations over the wipe area?"""
    ang = np.degrees(np.arccos(np.clip(a.normal @ b.normal, -1, 1)))
    rows = []
    for u in u_range:
        for v in v_range:
            p = a.to_base(u, v)
            rows.append((u, v, b.height(p) * 1000))
    return ang, rows
