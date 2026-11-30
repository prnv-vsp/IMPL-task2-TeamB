"""Run a mode in MuJoCo (same plans, controller, loop and safety as run_real.py).

    python run_sim.py                     # wipe, 3D viewer, real time
    python run_sim.py --mode hover        # float | hold | hover | wipe
    python run_sim.py --headless --plot   # fast, saves logs/sim_<mode>.png
    python run_sim.py --calib some_board.yaml   # any calibration file
    python run_sim.py --ink               # scribble ink first; the pad wipes it off
    python run_sim.py --tool pen --force 3      # pen instead of the duster (sim only)
"""
import argparse
from pathlib import Path

import numpy as np

import config as C
from board import Board
from control_loop import report, run
from impedance import CartesianImpedance
from sim_robot import MuJoCoRobot, viewer_tick
from trajectory import board_plan, hold_plan, probe_plan

LOG_DIR = Path(__file__).parent / "logs"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="wipe", choices=["float", "hold", "hover", "wipe"])
    p.add_argument("--calib", default=str(C.SIM_BOARD_YAML))
    p.add_argument("--tool", default="duster", choices=["duster", "pen"])
    p.add_argument("--gain-scale", type=float, default=1.0)
    p.add_argument("--ki", type=float, default=C.KI_TRANS)
    p.add_argument("--rot-gain-scale", type=float, default=1.0)
    p.add_argument("--speed-scale", type=float, default=1.0)
    p.add_argument("--force", type=float, default=C.CONTACT_FORCE)
    p.add_argument("--seconds", type=float, default=5.0, help="float/hold duration")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--ink", action="store_true", help="scribble ink in the wipe area first")
    a = p.parse_args()

    board = Board.load(a.calib)
    robot = MuJoCoRobot(board, tool=a.tool)
    s0 = robot.read_state()
    ctrl = CartesianImpedance(s0.q, gain_scale=a.gain_scale, ki=a.ki, rot_gain_scale=a.rot_gain_scale)
    if a.mode == "float":
        plan = hold_plan(s0.ee_pos, s0.ee_rot, a.seconds)
    elif a.mode == "hold":
        plan = probe_plan(s0.ee_pos, s0.ee_rot, a.seconds)
    else:
        plan = board_plan(board, s0.ee_pos, s0.ee_rot, a.mode, push=a.force, speed_scale=a.speed_scale)
    print(f"mode {a.mode}: {len(plan.segments)} segments, {plan.duration:.1f} s, board from {a.calib}")

    if a.ink:
        robot.scribble()
        ink0 = robot.ink_fraction()

    on_tick, viewer = None, None
    if not a.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        on_tick = viewer_tick(robot, viewer)

    log, reason = run(robot, plan, ctrl, board, spring=(a.mode != "float"), on_tick=on_tick)
    if viewer is not None:
        viewer.close()
    print(f"result: {reason}")
    print(report(log, board, a.force if a.mode == "wipe" else None))
    if a.ink:
        print(f"ink in the wipe area: {ink0:.2%} -> {robot.ink_fraction():.2%}")
    if a.plot:
        plot(log, board, a.mode)


def plot(log, board, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log["t"]
    h = np.array([board.height(p) for p in log["pos"]]) * 1000
    h_d = np.array([board.height(p) for p in log["target"]]) * 1000
    f = np.abs(log["f_ext"] @ board.normal)
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, h, label="pad")
    ax[0].plot(t, h_d, "--", label="target")
    ax[0].set_ylabel("height above board (mm)")
    ax[0].set_ylim(-5, 120)
    ax[1].plot(t, f, color="0.85", lw=0.5, label="raw (1 ms)")
    ax[1].plot(t, np.convolve(f, np.ones(20) / 20, mode="same"), label="20 ms avg")
    ax[1].plot(t, log["push"], "k--", label="asked")
    ax[1].set_ylabel("normal force (N)")
    ax[2].plot(t, np.linalg.norm(log["pos"] - log["target"], axis=1) * 1000, label="tracking error")
    ax[2].set_ylabel("mm")
    ax[2].set_xlabel("time (s)")
    for x in ax:
        x.legend(fontsize=8, loc="upper right")
        x.grid(alpha=0.3)
    fig.tight_layout()
    LOG_DIR.mkdir(exist_ok=True)
    out = LOG_DIR / f"sim_{mode}.png"
    fig.savefig(out, dpi=110)
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
