"""Map any SVG colour to one of the available pens (erasebot.drawing.strokes.PENS).

With one pen everything maps to it. With several, greys and near-black go to the darkest pen and
other colours to the pen with the closest hue (plain RGB distance would send grey to a colour).
"""
from __future__ import annotations

import colorsys

from .strokes import PENS


def _hsv(hex_color: str):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hsv(r, g, b)


def match_color(hex_color: str, pens: dict[str, str] | None = None) -> str:
    pens = PENS if pens is None else pens
    ids = list(pens)
    if len(ids) == 1:
        return ids[0]
    h, s, v = _hsv(hex_color)
    darkest = min(ids, key=lambda p: _hsv(pens[p])[2])
    coloured = [p for p in ids if _hsv(pens[p])[1] >= 0.25 and _hsv(pens[p])[2] >= 0.25]
    if s < 0.25 or v < 0.25 or not coloured:
        return darkest

    def hue_gap(p):
        d = abs(_hsv(pens[p])[0] - h)
        return min(d, 1 - d)
    return min(coloured, key=hue_gap)
