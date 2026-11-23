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
        if (ids_wanted is None or int(i) in ids_wanted) and int(i) not in found:
            found[int(i)] = np.asarray(c, float).reshape(4, 2)
    return found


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
