"""Quick dry run on the REAL FR3: trace a small square ABOVE the board, no contact.

Same controller, 1 kHz loop and safety checks as run_real.py, just a short plan:
    start -> above the first corner -> 4 sides of the square -> 5 cm up.

    python run_square.py --ip IP --calib CALIB --plan-only          # print the plan, robot not touched
    python run_square.py --ip IP --calib CALIB                      # 10 cm square, 8 cm above, 0.10 m/s
    python run_square.py --ip IP --calib CALIB --size 0.15 --speed 0.15 --height 0.06
    python run_square.py --ip IP --relative                         # NO board / calibration: square in the
                                                                    # horizontal plane around where the arm is now

Square centre in board coordinates (metres from marker corner 0): --u, --v.
Before starting: FCI on, arm guided ABOVE the board, tool roughly pointing down,
someone holding the external stop.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                              # noqa: E402
import faulthandler                          # noqa: E402
import sys                                   # noqa: E402
import time                                  # noqa: E402
from pathlib import Path                     # noqa: E402

import numpy as np                           # noqa: E402

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"
MAX_SPEED = 0.20     # m/s average per side; min-jerk peak is 1.875x -> stays under SAFETY max_speed 0.5


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", help="robot IP (FCI)")
    p.add_argument("--calib", help="board calibration YAML (not needed with --relative)")
    p.add_argument("--relative", action="store_true",
                   help="no board: square at the CURRENT height and orientation, starting where the arm is "
                        "(+x first, then +y in the base frame). Nothing moves up or down.")
    p.add_argument("--size", type=float, default=0.10, help="square side, m (default 0.10)")
    p.add_argument("--height", type=float, default=0.08, help="pad height above the board, m (default 0.08)")
    p.add_argument("--speed", type=float, default=0.10, help=f"average speed per side, m/s (max {MAX_SPEED})")
    p.add_argument("--u", type=float, default=None, help="square centre along u (marker 0 -> 1), m")
    p.add_argument("--v", type=float, default=None, help="square centre along v (marker 0 -> 3), m")
    p.add_argument("--gain-scale", type=float, default=1.0, help="translational stiffness scale (default 1.0)")
    p.add_argument("--settle", type=float, default=1.5,
                   help="seconds to hold the last point before finishing (soft gains settle slowly)")
    p.add_argument("--rot-gain-scale", type=float, default=1.0,
                   help="rotational stiffness scale (1.0 = K_ROT 150 Nm/rad)")
    p.add_argument("--ki", type=float, default=0.0, help="integral gain (0 = off; 1500 = sim value)")
    p.add_argument("--no-rt", action="store_true", help="don't raise the control thread to SCHED_FIFO 80")
    p.add_argument("--plan-only",action="store_true", help="print the plan and exit, no robot connection")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    a = p.parse_args()
    if not a.plan_only and not a.ip:
        p.error("--ip is required")
    if not a.relative and not a.calib:
        p.error("--calib is required (or use --relative)")
    if a.relative and a.plan_only:
        p.error("--plan-only needs a board; with --relative the path is printed before you type yes anyway")
    if not 0.02 <= a.size <= 0.30:
        p.error("--size must be between 0.02 and 0.30 m")
    if not 0.05 <= a.height <= 0.30:
        p.error("--height must be between 0.05 and 0.30 m (stay clear of the board)")
    if not 0.01 <= a.speed <= MAX_SPEED:
        p.error(f"--speed must be between 0.01 and {MAX_SPEED} m/s")
    return a


def square_plan(board, start_pos, R_start, centre_uv, size, height, speed):
    from trajectory import Plan
    cu, cv = centre_uv
    h = size / 2
    corners = [(cu - h, cv - h), (cu + h, cv - h), (cu + h, cv + h), (cu - h, cv + h), (cu - h, cv - h)]
    B = board.to_base
    plan = Plan(R_start, board.tool_rotation(R_start))
    plan.line(start_pos, B(*corners[0], height), min(speed, 0.15), min_t=1.5)   # get there, orientation ramps
    for a, b in zip(corners[:-1], corners[1:]):
        plan.line(B(*a, height), B(*b, height), speed)
    plan.line(B(*corners[-1], height), B(*corners[-1], height + 0.05), 0.05)     # lift 5 cm
    return plan, corners


def _say(msg):
    os.write(1, (msg + "\n").encode())        # unbuffered, shows up immediately


def _mode(robot):
    try:
        st = robot.robot.read_once()
        return f"{st.robot_mode}"
    except Exception as e:                    # noqa: BLE001
        return f"unknown ({type(e).__name__}: {e})"


def _errors(robot):
    """Why the last motion stopped (active last_motion_errors flags), '' if none."""
    try:
        e = robot.robot.read_once().last_motion_errors
        return ", ".join(n for n in dir(e) if not n.startswith("_") and getattr(e, n, False) is True)
    except Exception as ex:                   # noqa: BLE001
        return f"could not read ({ex})"


def _recover_if_reflex(robot):
    if "Reflex" not in _mode(robot):
        return
    _say(f"robot is in Reflex from the last motion. Reason: {_errors(robot) or 'none given'}")
    robot.robot.automatic_error_recovery()
    _say(f"error recovery done, robot mode now {_mode(robot)}")


def relative_plan(start_pos, R_start, size, speed):
    """Square in the horizontal plane at the current height; orientation is held as it is."""
    from trajectory import Plan
    p0 = np.asarray(start_pos, float)
    pts = [p0, p0 + [size, 0, 0], p0 + [size, size, 0], p0 + [0, size, 0], p0]
    plan = Plan(R_start, R_start)
    for a, b in zip(pts[:-1], pts[1:]):
        plan.line(a, b, speed)
    return plan


def try_realtime_priority():
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80))
        return "SCHED_FIFO priority 80"
    except (PermissionError, AttributeError, OSError) as e:
        return f"normal priority ({type(e).__name__})"


def main():
    a = parse()
    import config as C
    from board import Board
    from impedance import rot_error

    if a.relative:
        return main_relative(a)
    board = Board.load(a.calib)
    centre = (a.u if a.u is not None else float(np.mean(C.WIPE_U)),
              a.v if a.v is not None else float(np.mean(C.WIPE_V)))
    print("=" * 70)
    print(f"SQUARE dry run: {a.size * 100:.0f} cm side, {a.height * 100:.0f} cm above the board, "
          f"{a.speed:.2f} m/s, centre (u, v) = ({centre[0]:.3f}, {centre[1]:.3f}) m")
    print(f"gain={a.gain_scale} rot_gain={a.rot_gain_scale} ki={a.ki}   board: {a.calib} ({board.method}, {board.stamp})")
    for w in board.warnings():
        print(f"  WARNING: {w}")

    if a.plan_only:
        R0 = board.tool_rotation(np.eye(3))
        start = board.to_base(*centre, a.height + 0.15)
        print("(plan-only: pretending the pad starts 15 cm above the square centre)")
    else:
        from franka_robot import FrankaRobot
        _say(f"connecting to {a.ip}...")
        robot = FrankaRobot(a.ip)
        _recover_if_reflex(robot)
        s0 = robot.read_once()
        _say("connected, planning...")
        start, R0 = s0.ee_pos, s0.ee_rot

    plan, corners = square_plan(board, start, R0, centre, a.size, a.height, a.speed)
    print(f"pad now at {np.round(start, 3)} m (base frame), {board.height(start) * 100:.1f} cm above the board")
    for i, seg in enumerate(plan.segments):
        print(f"  segment {i}: to {np.round(seg.end, 3)} m in {seg.duration:.1f} s")
    print(f"total {plan.duration:.1f} s")

    problems = []
    first_dist = np.linalg.norm(plan.segments[0].end - start)
    if board.height(start) < 0.03:
        problems.append("pad is less than 3 cm above the board: guide the arm up first")
    if first_dist > 0.6:
        problems.append(f"first corner is {first_dist * 100:.0f} cm away (> 60 cm): guide the arm closer first")
    ang = np.degrees(np.linalg.norm(rot_error(board.tool_rotation(R0), R0)))
    if ang > 45:
        problems.append(f"tool is {ang:.0f} deg from pointing down (> 45): rotate it roughly downward first")
    reach = max(np.linalg.norm(s.end) for s in plan.segments)
    if reach > C.SAFETY["max_reach"]:
        problems.append(f"square reaches {reach:.2f} m from the base (> {C.SAFETY['max_reach']}): move it with --u/--v")
    if problems:
        print("\nREFUSING TO MOVE:")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(2)
    if a.plan_only:
        return
    execute(a, robot, plan, board, s0)


def main_relative(a):
    """No board, no calibration: square in the horizontal plane at the current height."""
    import config as C
    print("=" * 70)
    print(f"RELATIVE square (no board): {a.size * 100:.0f} cm side at the CURRENT height, {a.speed:.2f} m/s, "
          f"gain={a.gain_scale} ki={a.ki}")
    from franka_robot import FrankaRobot
    _say(f"connecting to {a.ip}...")
    robot = FrankaRobot(a.ip)
    _recover_if_reflex(robot)
    s0 = robot.read_once()
    _say("connected, planning...")
    plan = relative_plan(s0.ee_pos, s0.ee_rot, a.size, a.speed)
    print(f"pad now at {np.round(s0.ee_pos, 3)} m (base frame); it stays at z = {s0.ee_pos[2]:.3f} m the whole time")
    for i, seg in enumerate(plan.segments):
        print(f"  segment {i}: to {np.round(seg.end, 3)} m in {seg.duration:.1f} s")
    print(f"total {plan.duration:.1f} s")
    reach = max(np.linalg.norm(sg.end) for sg in plan.segments)
    if reach > C.SAFETY["max_reach"]:
        print(f"\nREFUSING TO MOVE: square reaches {reach:.2f} m from the base (> {C.SAFETY['max_reach']}): "
              "guide the arm closer to the robot first")
        sys.exit(2)
    print("Check: the square goes +x (away from the robot base), then +y. Nothing within "
          f"{a.size * 100:.0f} cm of the pad in those directions, and the pad clear of the table/board.")
    execute(a, robot, plan, None, s0)


def execute(a, robot, plan, board, s0):
    """Torque-control run of `plan` with progress output, watchdog and clean error reporting."""
    import config as C
    print(f"control thread: {try_realtime_priority() if not a.no_rt else 'normal priority (--no-rt)'}")
    print(f"robot mode before start: {_mode(robot)}")
    if not a.yes:
        print("\nHold the external stop. Ctrl-C ends the motion cleanly.")
        if input("Type 'yes' to start: ").strip().lower() != "yes":
            print("aborted, nothing moved")
            return

    from control_loop import report, run
    from impedance import CartesianImpedance
    ctrl = CartesianImpedance(s0.q, gain_scale=a.gain_scale, ki=a.ki, rot_gain_scale=a.rot_gain_scale)

    # --- progress + watchdog ---------------------------------------------------
    # Prints the plan time once a second. If the loop gets no new robot state for 3 s
    # (stuck inside libfranka), faulthandler prints where it hangs, even if the GIL is held.
    faulthandler.enable()
    seg_end = np.cumsum([s.duration for s in plan.segments])
    nxt = [1.0]

    def on_tick(i):
        if i % 100 == 0:
            faulthandler.dump_traceback_later(3.0, exit=False)
        t = robot.time()
        if t >= nxt[0]:
            nxt[0] += 1.0
            seg = int(np.searchsorted(seg_end, t))
            os.write(1, f"  t={t:5.1f} s / {plan.duration:.1f} s   segment {min(seg, len(seg_end) - 1)}   "
                        f"ticks {i}\n".encode())
        return True

    _say("starting torque control...")
    t_wall = time.time()
    faulthandler.dump_traceback_later(5.0, exit=False)
    try:
        log, reason = run(robot, plan, ctrl, board, spring=True, on_tick=on_tick, tail=a.settle)
    except Exception as e:                    # noqa: BLE001 - e.g. start rejected
        faulthandler.cancel_dump_traceback_later()
        _say(f"COULD NOT START: {type(e).__name__}: {e}")
        _say(f"robot mode {_mode(robot)}; reason: {_errors(robot) or 'none given'}")
        _recover_if_reflex(robot)
        sys.exit(1)
    faulthandler.cancel_dump_traceback_later()
    _say(f"control loop ended after {time.time() - t_wall:.1f} s wall time")

    print("=" * 70)
    print(f"result: {reason}")
    print(f"robot mode after: {_mode(robot)}")
    why = _errors(robot)
    if why:
        print(f"robot's reason (last_motion_errors): {why}")
    _recover_if_reflex(robot)
    print(report(log, board))
    LOG_DIR.mkdir(exist_ok=True)
    out = LOG_DIR / f"real_square_{time.strftime('%Y%m%d-%H%M%S')}.npz"
    np.savez(out, **log, reason=reason, mode="square_relative" if board is None else "square",
             gain_scale=a.gain_scale, ki=a.ki, board_T=(np.eye(4) if board is None else board.T),
             pad_below_tcp=C.DUSTER_PAD_BELOW_TCP)
    print(f"log: {out}")
    if len(log["t"]) and board is not None:
        from plotting import plot
        print(f"plot: {plot(log, board, out.with_suffix('.png'), out.stem)}")


if __name__ == "__main__":
    main()
