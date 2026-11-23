"""Helpers for the browser board view: PNG/JPEG encoding and grid rectangles."""
from __future__ import annotations

import base64

import cv2
import numpy as np

from ..contracts import InkGrid


def _data_uri(mime: str, data: bytes) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def mask_to_png_data_uri(mask_bool: np.ndarray, rgb_hex: str = "#1d1d1f", alpha: int = 230) -> str:
    """RGBA PNG data URI: transparent where False, the colour where True."""
    h = rgb_hex.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    img = np.zeros((*mask_bool.shape[:2], 4), np.uint8)
    img[mask_bool] = (b, g, r, alpha)                 # BGRA
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("PNG encoding failed")
    return _data_uri("image/png", buf.tobytes())


def image_to_png_data_uri(image_rgb: np.ndarray, max_px: int = 1600) -> str:
    """RGB image -> PNG data URI, downscaled so the longer side is at most max_px."""
    h, w = image_rgb.shape[:2]
    if max(h, w) > max_px:
        s = max_px / max(h, w)
        image_rgb = cv2.resize(image_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return _data_uri("image/png", buf.tobytes())


def image_to_jpeg_bytes(image_rgb: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def grid_rects(grid: InkGrid, selection: np.ndarray | None = None) -> list[list[float]]:
    """[x, y, w, h] in mm of each occupied cell (and selected, if a selection is given)."""
    sel = grid.occupied if selection is None else grid.occupied & selection.astype(bool)
    return [[round(v, 2) for v in grid.cell_rect(int(r), int(c))] for r, c in np.argwhere(sel)]
