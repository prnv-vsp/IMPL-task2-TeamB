"""The robot's home pose: 7 joint angles, kept in config/robot_home.json (in the repository, shared by the team).

Jobs start from and end at home. Set it in the UI (Robot mode): type the angles, or take the robot's current pose.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parents[2] / "config" / "robot_home.json"
# Franka's "ready" pose (same as impedance_sim/config.py Q_START), in degrees.
DEFAULT_DEG = [0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0]
# FR3 joint limits (degrees), from Franka's datasheet.
LIMITS_DEG = [(-157.5, 157.5), (-100.4, 100.4), (-157.5, 157.5), (-175.9, -4.9),
              (-159.7, 159.7), (30.5, 260.1), (-160.0, 160.0)]


def check(q_deg) -> list[float]:
    q = [float(v) for v in q_deg]
    if len(q) != 7 or not all(np.isfinite(q)):
        raise ValueError("The home pose needs 7 joint angles in degrees.")
    out = [f"joint {i + 1}: {v:.1f}° (limits {lo:g} to {hi:g})"
           for i, (v, (lo, hi)) in enumerate(zip(q, LIMITS_DEG)) if not lo + 2 <= v <= hi - 2]
    if out:
        raise ValueError("Too close to a joint limit: " + "; ".join(out))
    return q


def parse(text: str) -> list[float]:
    parts = [p for p in text.replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    try:
        return check([float(p) for p in parts])
    except ValueError as exc:
        raise ValueError(str(exc) if "joint" in str(exc) else "Write 7 numbers (degrees), e.g. 0, -45, 0, -135, "
                                                               "0, 90, 45.") from exc


def load(path: Path = CONFIG) -> dict:
    """{"q_deg": [...], "source": ..., "stamp": ...}; Franka's ready pose if there is no file yet."""
    try:
        data = json.loads(Path(path).read_text())
        data["q_deg"] = check(data["q_deg"])
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return {"q_deg": list(DEFAULT_DEG), "source": "Franka ready pose (default)", "stamp": None}


def save(q_deg, source: str, path: Path = CONFIG) -> dict:
    data = {"q_deg": [round(v, 2) for v in check(q_deg)], "source": source,
            "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n")
    return data


def q_rad(q_deg) -> np.ndarray:
    return np.radians(np.asarray(q_deg, float))
