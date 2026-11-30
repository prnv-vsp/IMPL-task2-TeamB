"""SVG -> board strokes (ported from DrawBot, assignment 1): parsing, sampling, ordering, hatching, pen colours."""
from __future__ import annotations

from .colors import match_color
from .hatching import FillSettings
from .strokes import DEFAULT_PEN, PENS, Placement, Stroke, StrokeList
from .svg_pipeline import SvgDrawing, SvgError, group_by_marker, load_svg, order_strokes, svg_to_strokes

__all__ = ["DEFAULT_PEN", "FillSettings", "PENS", "Placement", "Stroke", "StrokeList", "SvgDrawing", "SvgError",
           "group_by_marker", "load_svg", "match_color", "order_strokes", "svg_to_strokes"]
