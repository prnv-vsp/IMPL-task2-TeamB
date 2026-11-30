"""Access to Pranav's impedance control (impedance_sim/ at the repository root), unchanged.

His modules import each other flat (`import config as C`), so his folder goes on sys.path once.
Everything from there is imported through this module, so the rest of erasebot never touches sys.path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

IMPEDANCE_DIR = Path(__file__).resolve().parents[3] / "impedance_sim"


class LinkError(RuntimeError):
    """Pranav's code or one of its dependencies (mujoco, models, pylibfranka) is missing."""


def _path():
    if not (IMPEDANCE_DIR / "control_loop.py").exists():
        raise LinkError(f"Impedance control not found at {IMPEDANCE_DIR}.")
    p = str(IMPEDANCE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def core():
    """config, Board, control loop pieces and the controller (no robot backend)."""
    _path()
    try:
        import config
        from board import Board
        from control_loop import Safety, report, run
        from impedance import CartesianImpedance
    except ImportError as exc:
        raise LinkError(f"Impedance control could not be loaded: {exc}") from exc
    return config, Board, Safety, run, report, CartesianImpedance


def sim_robot_class():
    _path()
    try:
        from sim_robot import MuJoCoRobot
    except ImportError as exc:
        raise LinkError(f"MuJoCo is missing ({exc}): pip install -r requirements.txt") from exc
    config = core()[0]
    if not (config.FR3_MODEL_DIR / "fr3.xml").exists() or not (config.FRANKA_HAND_DIR / "hand.xml").exists():
        raise LinkError("FR3 / Franka Hand models missing: see impedance_sim/README.md (mujoco_menagerie in "
                        "~/franka_models).")
    return MuJoCoRobot


def realtime_kernel() -> bool:
    import os
    return "PREEMPT_RT" in os.uname().version


def franka_robot_class():
    _path()
    try:
        import pylibfranka
        from franka_robot import FrankaRobot
        if not realtime_kernel() and not getattr(pylibfranka, "_erasebot_rt_patch", False):
            # Pranav's FrankaRobot asks for RealtimeConfig.kEnforce, which refuses to start without a real-time
            # kernel. On a laptop take kIgnore (like Yash): it runs, but the 1 kHz loop may break off with a
            # communication error. The lab PC has the real-time kernel.
            _Robot = pylibfranka.Robot

            def _robot(ip, realtime_config=None, *args, **kw):
                return _Robot(ip, pylibfranka.RealtimeConfig.kIgnore, *args, **kw)
            pylibfranka.Robot = _robot
            pylibfranka._erasebot_rt_patch = True
    except ImportError as exc:
        raise LinkError(f"pylibfranka is missing ({exc}). Install the version that matches the robot's "
                        "firmware (lab PC).") from exc
    return FrankaRobot


def board_for(geometry, backend: str, tool: str = "pen"):
    """Pranav's Board for a job: the calibration if there is one, else (sim only) his simulated board.
    tool "eraser": the plane the eraser pad touched, if the eraser has its own touch calibration."""
    config, Board, *_ = core()
    if geometry.T_base_drawing is not None:
        T = np.asarray(geometry.frame_for(tool), float)
        corners = []
        for xy in (geometry.marker_centres_mm()[k] for k in range(4)):
            u, v = geometry.to_drawing(*xy)
            corners.append(T[:3, 3] + T[:3, :3] @ np.array([float(u), float(v), 0.0]))
        source = geometry.source + (" (eraser touched plane)" if T is not geometry.T_base_drawing else "")
        return Board(T, corners, source=source)
    if backend == "sim":
        return Board.load(config.SIM_BOARD_YAML)
    raise LinkError("The board is not calibrated: calibrate it (Board mode) before running on the robot.")


def sim_board_size_mm() -> tuple[float, float]:
    """Width and height (marker 0->1, 0->3) of the simulated board, in mm."""
    config, Board, *_ = core()
    b = Board.load(config.SIM_BOARD_YAML)
    local = np.array([b.to_board(p) for p in b.corners])
    return float(np.ptp(local[:, 0]) * 1000), float(np.ptp(local[:, 1]) * 1000)
