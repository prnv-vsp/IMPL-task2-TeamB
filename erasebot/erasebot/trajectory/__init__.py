"""Erase trajectory: dirty grid -> ordered erase path / board strokes."""
from __future__ import annotations

from .erase_path import plan_erase_path

__all__ = ["plan_erase_path"]