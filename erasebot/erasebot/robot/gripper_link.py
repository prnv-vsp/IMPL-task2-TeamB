"""The Franka Hand from the UI (pylibfranka.Gripper, its own connection next to FCI). Uses Pranav's gripper.py
numbers: grasp width (duster handle in Yash's printed fingers), force, tolerance."""
from __future__ import annotations

from . import link

OPEN_WIDTH = 0.040          # m, enough to put the handle in
SPEED = 0.02                # m/s


def _parts(ip):
    config = link.core()[0]
    link.franka_robot_class()                       # pylibfranka present (and the RT patch applied)
    import pylibfranka as plf
    return config, plf.Gripper(ip)


def status(ip) -> dict:
    config, g = _parts(ip)
    s = g.read_once()
    ok = bool(s.is_grasped) and abs(s.width - config.GRIP_WIDTH) <= config.GRIP_EPSILON
    return {"width_mm": s.width * 1000, "max_mm": s.max_width * 1000, "grasped": bool(s.is_grasped),
            "ok": ok, "expected_mm": config.GRIP_WIDTH * 1000, "tol_mm": config.GRIP_EPSILON * 1000}


def action(ip, what: str, force_n: float | None = None) -> dict:
    """what: home (open fully and close once, after power-on), open, grasp. Returns the status afterwards."""
    config, g = _parts(ip)
    if what == "home":
        g.homing()
    elif what == "open":
        g.move(OPEN_WIDTH, SPEED)
    elif what == "grasp":
        g.grasp(config.GRIP_WIDTH, SPEED, force_n or config.GRIP_FORCE, config.GRIP_EPSILON, config.GRIP_EPSILON)
    else:
        raise ValueError(what)
    return status(ip)
