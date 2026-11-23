"""Run the impedance controller on the REAL FR3 (lab PC, RT kernel, pylibfranka).

Bring-up order (do not skip):
    python check_robot.py --ip IP --calib CALIB              # reads only, no motion
    python run_real.py --ip IP --mode float                  # arm floats, timing check
    python run_real.py --ip IP --mode hold                   # holds where it is, soft
    python run_real.py --ip IP --mode hover --calib CALIB    # zigzag 5 cm ABOVE the board
    python run_real.py --ip IP --mode wipe  --calib CALIB --force 3
    python run_real.py --ip IP --mode wipe  --calib CALIB --force 10 --gain-scale 1.0 --ki 1500 --speed-scale 1.0

CALIB = board_calibration.yaml from Yash's camera calibration, or
        calib/board_manual.yaml from calibrate_manual.py (same format).

Before starting: Franka Hand selected in Desk, duster grasped (python gripper.py --ip IP grasp),
FCI on, arm placed by hand ABOVE the board, tool roughly pointing down,
someone holding the external stop.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # tiny matrices: threads only add jitter

import argparse                              # noqa: E402
import sys                                   # noqa: E402
import time                                  # noqa: E402
from pathlib import Path                     # noqa: E402

import numpy as np                           # noqa: E402

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", help="robot IP (FCI)")
    p.add_argument("--mode", required=True, choices=["float", "hold", "hover", "wipe"])
    p.add_argument("--calib", help="board calibration YAML (needed for hover / wipe)")
    p.add_argument("--gain-scale", type=float, default=None, help="default config.REAL['gain_scale']")
    p.add_argument("--rot-gain-scale", type=float, default=None, help="default config.REAL['rot_gain_scale']")
    p.add_argument("--speed-scale", type=float, default=None, help="default config.REAL['speed_scale']")
    p.add_argument("--ki", type=float, default=None, help="integral gain, default config.REAL['ki'] (0 = off)")
    p.add_argument("--force", type=float, help="push force in N (required for wipe)")
    p.add_argument("--seconds", type=float, default=10.0, help="float / hold duration")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--skip-gripper-check", action="store_true",
                   help="don't require the gripper to report the duster as grasped (hover/wipe)")
    p.add_argument("--fake-robot", action="store_true",
                   help="TEST ONLY: use tests/fake_pylibfranka (MuJoCo) instead of the robot")
    a = p.parse_args()
    if a.fake_robot:
        sys.path.insert(0, str(HERE / "tests" / "fake_pylibfranka"))
        a.ip = a.ip or "fake"
    if not a.ip:
        p.error("--ip is required")
    if a.mode in ("hover", "wipe") and not a.calib:
        p.error(f"--mode {a.mode} needs --calib (board position)")
    if a.mode == "wipe" and a.force is None:
        p.error("--mode wipe needs an explicit --force (start with 3)")
    return a


def try_realtime_priority():
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80))
        return "SCHED_FIFO priority 80"
    except (PermissionError, AttributeError, OSError) as e:
        return f"normal priority ({type(e).__name__}); add your user to the realtime group"


def main():
    a = parse()
    import config as C
    from board import Board
    from control_loop import report, run
    from franka_robot import FrankaRobot
    from impedance import rot_error, CartesianImpedance
    from trajectory import board_plan, hold_plan, probe_plan

    pick = lambda v, k: C.REAL[k] if v is None else v          # noqa: E731
    gain, rot, speed = pick(a.gain_scale, "gain_scale"), pick(a.rot_gain_scale, "rot_gain_scale"), \
        pick(a.speed_scale, "speed_scale")
    ki = pick(a.ki, "ki")
    board = Board.load(a.calib) if a.calib else None

    print("=" * 70)
    print(f"REAL FR3  mode={a.mode}  gain={gain} rot_gain={rot} speed={speed} ki={ki} force={a.force}"
          + ("   [FAKE ROBOT]" if a.fake_robot else ""))
    if board is not None:
        print(f"board: {a.calib}  ({board.method}, {board.stamp})")
        for w in board.warnings():
            print(f"  WARNING: {w}")
        if board.residuals_mm and max(abs(r) for r in board.residuals_mm) > 3:
            print(f"  WARNING: calibration residuals {board.residuals_mm} mm (> 3 mm)")
    from franka_robot import tool_load
    print(f"tool: pad {C.DUSTER_PAD_BELOW_TCP * 1000:.0f} mm below hand TCP, "
          f"load {tool_load()[0]:.3f} kg (duster{' + camera' if C.CAMERA_ON_HAND else ''})")

    robot = FrankaRobot(a.ip)
    s0 = robot.read_once()
    print(f"pad now at {np.round(s0.ee_pos, 3)} m (base frame)")

    # ---- pre-flight checks ---------------------------------------------------
    problems = []
    if a.mode == "float":
        plan = hold_plan(s0.ee_pos, s0.ee_rot, a.seconds)
    elif a.mode == "hold":
        plan = probe_plan(s0.ee_pos, s0.ee_rot, a.seconds)
    else:
        h0 = board.height(s0.ee_pos)
        R_t = board.tool_rotation(s0.ee_rot)
        ang = np.degrees(np.linalg.norm(rot_error(R_t, s0.ee_rot)))
        plan = board_plan(board, s0.ee_pos, s0.ee_rot, a.mode, push=a.force or 0.0, speed_scale=speed)
        entry = plan.segments[0].end
        dist = np.linalg.norm(entry - s0.ee_pos)
        print(f"pad is {h0 * 100:.1f} cm above the board; tool is {ang:.0f} deg from 'pointing into board'")
        print(f"first move: {dist * 100:.0f} cm straight to the entry point "
              f"{C.ENTRY_HEIGHT * 100:.0f} cm above the first wipe corner")
        if h0 < 0.03:
            problems.append("pad is less than 3 cm above the board: guide the arm up first")
        if dist > 0.6:
            problems.append("entry point is > 60 cm away: guide the arm closer to the board first")
        if ang > 45:
            problems.append("tool is > 45 deg from pointing down: rotate it roughly downward first")
        if not a.skip_gripper_check:
            import pylibfranka as plf
            from gripper import grasp_ok
            gs = plf.Gripper(a.ip).read_once()
            print(f"gripper: width {gs.width * 1000:.1f} mm, grasped {gs.is_grasped}")
            if not grasp_ok(gs, C):
                problems.append(f"duster not held (expected {C.GRIP_WIDTH * 1000:.1f} mm, grasped): "
                                f"python gripper.py --ip {a.ip} grasp")
    if problems:
        print("\nREFUSING TO MOVE:")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(2)

    print(f"plan: {len(plan.segments)} segments, {plan.duration:.1f} s")
    print(f"control thread: {try_realtime_priority()}")
    if not a.yes:
        print("\nHold the external stop. Ctrl-C ends the motion cleanly.")
        if input("Type 'yes' to start: ").strip().lower() != "yes":
            print("aborted, nothing moved")
            return

    s_start = s0
    ctrl = CartesianImpedance(s_start.q, gain_scale=gain, ki=ki, rot_gain_scale=rot)
    log, reason = run(robot, plan, ctrl, board, spring=(a.mode != "float"))

    print("=" * 70)
    print(f"result: {reason}")
    print(report(log, board, a.force if a.mode == "wipe" else None))
    if a.mode == "hold" and reason == "done":
        for name, te in zip(("after lifting 5 cm", "after coming back"), plan.settle_times):
            m = (log["t"] > te - 0.5) & (log["t"] < te)
            off = np.linalg.norm(log["pos"][m] - log["target"][m], axis=1).mean() * 1000
            print(f"resting offset {name}: {off:.1f} mm")
        print("  (joint friction vs. spring. > 5 mm -> try --ki 1500, see README)")
    sr = robot.success_rate()
    if sr is not None:
        print(f"robot control_command_success_rate (last): {sr:.3f}"
              + ("   <-- below 0.95: Python loop too slow / jittery" if sr < 0.95 else ""))

    LOG_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = LOG_DIR / f"real_{a.mode}_{stamp}{'_FAKE' if a.fake_robot else ''}.npz"
    np.savez(out, **log, reason=reason, mode=a.mode, gain_scale=gain, rot_gain_scale=rot,
             speed_scale=speed, ki=ki,
             force=a.force or 0.0, board_T=(board.T if board is not None else np.eye(4)),
             pad_below_tcp=C.DUSTER_PAD_BELOW_TCP)
    print(f"log: {out}")
    if board is not None and len(log["t"]):
        from plotting import plot
        print(f"plot: {plot(log, board, out.with_suffix('.png'), out.stem)}")


if __name__ == "__main__":
    main()
