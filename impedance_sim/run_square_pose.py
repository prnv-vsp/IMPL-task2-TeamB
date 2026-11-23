"""Dry run on the REAL FR3 with the robot's OWN controller: a small square ABOVE the board, no contact.

Why this exists: run_square.py / run_real.py compute the impedance torques in Python every 1 ms. On the
lab NUC that loop is too slow and the robot aborts with "communication_constraints_violation".
Here the robot's internal controller (C++, on the robot) does the control; Python only sends the next
pose of the path each tick (~15 us of work), like move_x.py. Same path and same pre-checks as run_square.py.

    python run_square_pose.py --ip IP --calib CALIB --plan-only     # print the path, robot not touched
    python run_square_pose.py --ip IP --calib CALIB                 # 10 cm square, 8 cm above, 0.10 m/s
    python run_square_pose.py --ip IP --calib CALIB --v 0.25 --speed 0.15

No contact / no force control here: this is for checking the calibration and the path only.
Before starting: FCI on, arm guided ABOVE the board (elbow bent, not near a singular pose),
tool roughly pointing down, someone holding the external stop.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gc                                    # noqa: E402
import sys                                   # noqa: E402
import time                                  # noqa: E402

import numpy as np                           # noqa: E402

import run_square as RS                      # noqa: E402  (argument parsing, plan, helpers)


def _pose16(pos, R):
    """4x4 transform as libfranka wants it: 16 values, column-major."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T.reshape(-1, order="F").tolist()


def main():
    a = RS.parse()
    import config as C
    from board import Board
    from impedance import rot_error

    board = Board.load(a.calib)
    centre = (a.u if a.u is not None else float(np.mean(C.WIPE_U)),
              a.v if a.v is not None else float(np.mean(C.WIPE_V)))
    print("=" * 70)
    print(f"SQUARE dry run, ROBOT'S OWN CONTROLLER (Cartesian pose): {a.size * 100:.0f} cm side, "
          f"{a.height * 100:.0f} cm above the board, {a.speed:.2f} m/s, centre (u, v) = ({centre[0]:.3f}, {centre[1]:.3f}) m")
    print(f"board: {a.calib} ({board.method}, {board.stamp})")
    for w in board.warnings():
        print(f"  WARNING: {w}")

    if a.plan_only:
        start, R0 = board.to_base(*centre, a.height + 0.15), board.tool_rotation(np.eye(3))
        print("(plan-only: pretending the pad starts 15 cm above the square centre)")
    else:
        from franka_robot import FrankaRobot, _as_T
        RS._say(f"connecting to {a.ip}...")
        robot = FrankaRobot(a.ip)                  # sets EE = duster pad, load, collision thresholds
        RS._recover_if_reflex(robot)
        s0 = robot.read_once()
        start, R0 = s0.ee_pos, s0.ee_rot
        RS._say("connected, planning...")

    plan, _ = RS.square_plan(board, start, R0, centre, a.size, a.height, a.speed)
    print(f"pad now at {np.round(start, 3)} m (base frame), {board.height(start) * 100:.1f} cm above the board")
    for i, seg in enumerate(plan.segments):
        print(f"  segment {i}: to {np.round(seg.end, 3)} m in {seg.duration:.1f} s")
    print(f"total {plan.duration:.1f} s")

    problems = []
    if board.height(start) < 0.03:
        problems.append("pad is less than 3 cm above the board: guide the arm up first")
    d = np.linalg.norm(plan.segments[0].end - start)
    if d > 0.6:
        problems.append(f"first corner is {d * 100:.0f} cm away (> 60 cm): guide the arm closer first")
    ang = np.degrees(np.linalg.norm(rot_error(board.tool_rotation(R0), R0)))
    if ang > 45:
        problems.append(f"tool is {ang:.0f} deg from pointing down (> 45): rotate it roughly downward first")
    reach = max(np.linalg.norm(s.end) for s in plan.segments)
    if reach > C.SAFETY["max_reach"]:
        problems.append(f"square reaches {reach:.2f} m from the base (> {C.SAFETY['max_reach']}): move it with --u/--v")
    low = min(board.height(s.end) for s in plan.segments)
    if low < 0.04:
        problems.append(f"path goes down to {low * 100:.1f} cm above the board (< 4 cm): raise --height")
    if problems:
        print("\nREFUSING TO MOVE:")
        for pr in problems:
            print(f"  - {pr}")
        sys.exit(2)
    if a.plan_only:
        return

    print(f"control thread: {RS.try_realtime_priority() if not a.no_rt else 'normal priority (--no-rt)'}")
    if not a.yes:
        print("\nHold the external stop. Ctrl-C ends the motion.")
        if input("Type 'yes' to start: ").strip().lower() != "yes":
            print("aborted, nothing moved")
            return

    plf = robot.plf
    RS._say("starting Cartesian pose control...")
    active = robot.robot.start_cartesian_pose_control(plf.ControllerMode.JointImpedance)
    reason, t, ticks, nxt = "done", 0.0, 0, 1.0
    err_max = 0.0
    t_wall = time.time()
    gc.disable()
    try:
        state, period = active.readOnce()
        # Start the path exactly at the pose the robot is commanding now (no jump on the first tick).
        T0 = _as_T(state.O_T_EE_c)
        plan, _ = RS.square_plan(board, T0[:3, 3].copy(), T0[:3, :3].copy(), centre, a.size, a.height, a.speed)
        T_end = plan.duration
        while True:
            t += period.to_sec()
            pos, R, _ = plan(t)
            cmd = plf.CartesianPose(_pose16(pos, R))
            done = t >= T_end
            if done:
                cmd.motion_finished = True
            active.writeOnce(cmd)
            ticks += 1
            if done:
                break
            if t >= nxt:
                nxt += 1.0
                ee = np.asarray(state.O_T_EE, float)
                e = np.linalg.norm(ee[12:15] - pos) if ee.ndim == 1 else 0.0   # col-major: translation at 12..14
                err_max = max(err_max, e)
                os.write(1, f"  t={t:5.1f} s / {T_end:.1f} s   pad-to-path {e * 1000:5.1f} mm   ticks {ticks}\n".encode())
            state, period = active.readOnce()
    except KeyboardInterrupt:
        reason = "stopped by user (Ctrl-C): the robot stops its motion by itself"
    except Exception as e:                       # noqa: BLE001 - robot aborted: do NOT touch `active` again
        reason = f"ERROR: {type(e).__name__}: {e}"
    finally:
        gc.enable()
    del active

    print("=" * 70)
    print(f"result: {reason}")
    print(f"{ticks} ticks in {time.time() - t_wall:.1f} s wall time; largest pad-to-path distance seen {err_max * 1000:.1f} mm")
    print(f"robot mode after: {RS._mode(robot)}")
    why = RS._errors(robot)
    if why:
        print(f"robot's reason (last_motion_errors): {why}")
    RS._recover_if_reflex(robot)


if __name__ == "__main__":
    main()
