"""The Franka Hand from the UI (pylibfranka.Gripper, its own connection next to FCI).

A grasp tells the gripper which object width to expect (width +- epsilon). If the fingers stop at another width the
gripper reports the grasp as FAILED and lets go of the force: the fingers open a little. So the width is per tool:
  * eraser (duster): Pranav's numbers, 9.4 mm +- 4 mm for the 27 mm handle in Yash's printed fingers;
  * pen: measured. Until it is known, "grasp any" closes on whatever is there (0..80 mm), holds with the full force and
    saves the measured width (config/gripper.json); later grasps expect that width +- 3 mm.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import link

OPEN_WIDTH = 0.040          # m, enough to put the handle in
SPEED = 0.02                # m/s
ANY_OUTER = 0.080           # m: "grasp any" accepts every width from 0 to the full opening
PEN_EPSILON = 0.003         # m, accepted error around the measured pen width
CONFIG = Path(__file__).resolve().parents[2] / "config" / "gripper.json"


def _parts(ip):
    config = link.core()[0]
    link.franka_robot_class()                       # pylibfranka present (and the RT patch applied)
    import pylibfranka as plf
    return config, plf.Gripper(ip)


def saved() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def save_pen_width(width_m: float) -> None:
    data = {**saved(), "pen_width_mm": round(width_m * 1000, 2), "pen_width_stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(data, indent=2) + "\n")


def expected(tool: str):
    """(width m, epsilon m) the grasp of `tool` should end at, or None (pen not measured yet)."""
    config = link.core()[0]
    if tool == "eraser":
        return config.GRIP_WIDTH, config.GRIP_EPSILON
    w = saved().get("pen_width_mm")
    return (w / 1000, PEN_EPSILON) if w else None


def status(ip, tool: str = "eraser") -> dict:
    _, g = _parts(ip)
    s = g.read_once()
    exp = expected(tool)
    ok = bool(s.is_grasped) and (exp is None or abs(s.width - exp[0]) <= exp[1])
    return {"tool": tool, "width_mm": s.width * 1000, "max_mm": s.max_width * 1000, "grasped": bool(s.is_grasped),
            "ok": ok, "expected_mm": None if exp is None else exp[0] * 1000,
            "tol_mm": None if exp is None else exp[1] * 1000}


def action(ip, what: str, force_n: float | None = None, tool: str = "eraser") -> dict:
    """what: home (open fully and close once, after power-on), open, grasp (the width `tool` expects; a pen that is
    not measured yet is grasped at any width and measured), measure (grasp any width, save it as the pen's)."""
    config, g = _parts(ip)
    force = force_n or config.GRIP_FORCE
    if what == "home":
        g.homing()
    elif what == "open":
        g.move(OPEN_WIDTH, SPEED)
    elif what in ("grasp", "measure"):
        exp = None if what == "measure" else expected(tool)
        if exp is None:                              # unknown width: hold whatever is there, then remember it
            g.grasp(0.0, SPEED, force, 0.0, ANY_OUTER)
            s = g.read_once()
            if s.is_grasped and tool == "pen":
                save_pen_width(s.width)
        else:
            g.grasp(exp[0], SPEED, force, exp[1], exp[1])
    else:
        raise ValueError(what)
    return status(ip, tool)
