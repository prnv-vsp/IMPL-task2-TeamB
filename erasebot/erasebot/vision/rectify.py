"""ArUco markers -> homography image px -> board mm -> rectified board raster."""
from __future__ import annotations

import cv2
import numpy as np

from ..board import MARKER_IDS, BoardGeometry
from ..contracts import BoardView

_DETECTOR = None


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        _DETECTOR = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    return _DETECTOR


def detect_markers(image_rgb: np.ndarray, ids_wanted=MARKER_IDS) -> dict[int, np.ndarray]:
    """Marker id -> 4x2 corner array in image px (TL, TR, BR, BL of the marker).

    Board markers (0-3) by default; pass other ids for the tool markers (pen 4, eraser 5), or None for all.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    corners, ids, _ = _detector().detectMarkers(gray)
    found: dict[int, np.ndarray] = {}
    for c, i in zip(corners, [] if ids is None else ids.ravel()):
        if ids_wanted is not None and int(i) not in ids_wanted:
            continue
        c = np.asarray(c, float).reshape(4, 2)
        # The same id twice (e.g. another group's smaller markers on the board): keep the bigger one.
        if int(i) not in found or _side(c) > _side(found[int(i)]):
            found[int(i)] = c
    return found


def _side(corners) -> float:
    return float(np.linalg.norm(np.diff(np.vstack([corners, corners[:1]]), axis=0), axis=1).mean())


def layout_problem(markers: dict[int, np.ndarray]) -> str | None:
    """With all 4 board markers in view: None if they sit as agreed, else what looks wrong.

    Agreed layout (Yash's marker sheet, Pranav's board frame), seen from above:  3 2 / 0 1. Going 0 -> 1 -> 2 -> 3
    must walk around the board (no crossing), counter-clockwise seen from above (= clockwise in the image, y down).
    """
    if not all(i in markers for i in MARKER_IDS):
        return None
    c = {i: markers[i].mean(axis=0) for i in MARKER_IDS}

    def area(order):          # signed area in image coordinates (x right, y down)
        p = np.array([c[i] for i in order])
        return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))

    def simple(order):        # the quad does not cross itself
        p = [c[i] for i in order]

        def cross(a, b, q, r):
            d = lambda u, v, w: np.sign((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))
            return d(a, b, q) != d(a, b, r) and d(q, r, a) != d(q, r, b)
        return not cross(p[0], p[1], p[2], p[3]) and not cross(p[1], p[2], p[3], p[0])

    if simple((0, 1, 2, 3)):
        return None if area((0, 1, 2, 3)) < 0 else ("The markers are mirrored: 1 and 3 are swapped "
                                                     "(seen from above it must be 3 2 / 0 1).")
    for a, b in ((2, 3), (1, 2), (0, 1), (0, 3), (1, 3), (0, 2)):
        order = [b if i == a else a if i == b else i for i in (0, 1, 2, 3)]
        if simple(order) and area(order) < 0:
            return (f"Markers {a} and {b} are swapped: marker 2 must be diagonal to marker 0 "
                    "(seen from above: 3 2 / 0 1). Swap the two printed markers on the board.")
    return "The markers are not in the agreed layout (seen from above: 3 2 / 0 1)."


def homography(markers: dict[int, np.ndarray], board: BoardGeometry) -> np.ndarray | None:
    """3x3 image px -> board mm from marker centres and corners. Needs at least 2 markers."""
    ids = [i for i in MARKER_IDS if i in markers]
    if len(ids) < 2:
        return None
    h = board.marker_size_mm / 2
    offs = np.array([(-h, -h), (h, -h), (h, h), (-h, h)])
    src, dst = [], []
    for i in ids:
        c = np.asarray(board.marker_centres_mm()[i], float)
        corners = np.asarray(markers[i], float).reshape(4, 2)
        src += [*corners, corners.mean(axis=0)]
        dst += [*(c + offs), c]
    H, _ = cv2.findHomography(np.array(src, np.float32), np.array(dst, np.float32), 0)
    return None if H is None else np.asarray(H, float)


def rectify(frame_or_image, board: BoardGeometry, px_per_mm: float = 2.0,
            mask: np.ndarray | None = None, H: np.ndarray | None = None) -> BoardView | None:
    """Warp the camera image (and optional bool mask) onto the board raster. None if no homography."""
    image = getattr(frame_or_image, "image", frame_or_image)
    found: tuple[int, ...] = ()
    if H is None:
        markers = detect_markers(image)
        found = tuple(sorted(markers))
        H = homography(markers, board)
        if H is None:
            return None
    size = (round(board.width_mm * px_per_mm), round(board.height_mm * px_per_mm))
    M = np.diag([px_per_mm, px_per_mm, 1.0]) @ H
    warped = cv2.warpPerspective(image, M, size, flags=cv2.INTER_LINEAR)
    wmask = None
    if mask is not None:
        wm = cv2.warpPerspective(mask.astype(np.uint8) * 255, M, size, flags=cv2.INTER_NEAREST)
        wmask = wm > 127
    return BoardView(image=warped, px_per_mm=px_per_mm, H_img_to_board=H, markers_found=found, mask=wmask)


def marker_regions_mm(board: BoardGeometry, pad_mm: float = 5.0) -> list[tuple[float, float, float, float]]:
    """(x0, y0, x1, y1) squares around each marker, clipped to the board; ignore these as ink."""
    half = board.marker_size_mm / 2 + pad_mm
    return [(max(0.0, cx - half), max(0.0, cy - half),
             min(board.width_mm, cx + half), min(board.height_mm, cy + half))
            for cx, cy in board.marker_centres_mm().values()]


def annotate(image_rgb: np.ndarray, markers: dict[int, np.ndarray]) -> np.ndarray:
    """Copy of the image with marker outlines, ids and an 'n/4 markers' label (live camera view)."""
    out = image_rgb.copy()
    scale = max(0.6, out.shape[1] / 1280)
    th = max(1, round(2 * scale))
    for i, c in markers.items():
        pts = np.asarray(c, np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, (0, 220, 0), th)
        cx, cy = np.asarray(c).mean(axis=0)
        cv2.putText(out, str(i), (int(cx) - 8, int(cy) + 8), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 220, 0), th, cv2.LINE_AA)
    n = len(markers)
    color = (0, 200, 0) if n >= 4 else (255, 0, 0)
    cv2.putText(out, f"{n}/4 markers", (10, int(34 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1,
                color, th + 1, cv2.LINE_AA)
    return out
