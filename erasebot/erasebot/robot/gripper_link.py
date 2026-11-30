"""The Franka Hand from the UI (pylibfranka.Gripper, its own connection next to FCI).

A grasp tells the gripper which object width to expect (width +- epsilon). If the fingers stop at another width the
gripper reports the grasp as FAILED and lets go of the force: the fingers open a little. So the width is per tool:
  * eraser: 13.7 mm +- 4 mm, measured on the FR3 (2026-11-30: the fingers stop at 13.7 mm on the real adapter;
    Pranav's nominal 9.4 mm, and 4.4 mm tried after it, made every grasp "fail" and the fingers let go a little),
    unless a measured width is saved;
  * pen: measured. Until it is known, "grasp any" closes on whatever is there (0..80 mm), holds with the full force and
    saves the measured width (config/gripper.json); later grasps expect that width +- 3 mm.
"Measure" saves the measured width for either tool; a saved width is then expected +- 3 mm.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import link

OPEN_WIDTH = 0.040          # m, enough to put the handle in
SPEED = 0.02                # m/s
ANY_OUTER = 0.080           # m: "grasp any" accepts every width from 0 to the full opening
EPSILON = 0.003             # m, accepted error around a measured tool width
ERASER_WIDTH = 0.0137       # m, eraser grasp width without a measurement: measured on the FR3 (= config.GRIP_WIDTH)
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


def save_width(tool: str, width_m: float) -> None:
    """Remember the measured grasp width of `tool` ("pen" or "eraser") in config/gripper.json."""
    data = {**saved(), f"{tool}_width_mm": round(width_m * 1000, 2),
            f"{tool}_width_stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(data, indent=2) + "\n")


def save_pen_width(width_m: float) -> None:
    save_width("pen", width_m)


def expected(tool: str):
    """(width m, epsilon m) the grasp of `tool` should end at, or None (pen not measured yet)."""
    w = saved().get(f"{tool}_width_mm")
    if w:
        return w / 1000, EPSILON
    if tool == "eraser":
        return ERASER_WIDTH, link.core()[0].GRIP_EPSILON
    return None


def status(ip, tool: str = "eraser") -> dict:
    _, g = _parts(ip)
    s = g.read_once()
    exp = expected(tool)
    ok = bool(s.is_grasped) and (exp is None or abs(s.width - exp[0]) <= exp[1])
    return {"tool": tool, "width_mm": s.width * 1000, "max_mm": s.max_width * 1000, "grasped": bool(s.is_grasped),
            "ok": ok, "expected_mm": None if exp is None else exp[0] * 1000,
            "tol_mm": None if exp is None else exp[1] * 1000}


def action(ip, what: str, force_n: float | None = None, tool: str = "eraser") -> dict:
    """what: home (open fully and close once, after power-on), open, grasp (the width `tool` expects; a tool that is
    not measured yet is grasped at any width and measured), measure (grasp any width, save it as the tool's)."""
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
            if s.is_grasped:
                save_width(tool, s.width)
        else:
            g.grasp(exp[0], SPEED, force, exp[1], exp[1])
    else:
        raise ValueError(what)
    return status(ip, tool)
