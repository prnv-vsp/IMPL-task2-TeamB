#!/usr/bin/env python3
"""Smallest possible motion test for the FR3: move the hand a fixed distance along x (or y / z) and back.

Uses the robot's OWN Cartesian pose controller (libfranka start_cartesian_pose_control): this script only sends a
smooth minimum-jerk target, Franka's controller does the tracking. So it tests the robot, the network and the
real-time setup, independent of our impedance controller.

    cd IMPL-task2-TeamB
    erasebot/.venv/bin/python test_robot/move_x.py                    # +5 cm along base x and back, asks first
    erasebot/.venv/bin/python test_robot/move_x.py --dx 0.03 --axis z # 3 cm up and back
    erasebot/.venv/bin/python test_robot/move_x.py --dx -0.05 --no-back

Before: Desk -> Execution mode, Activate FCI, brakes open, nothing within reach of the moving hand,
someone holding the external stop. The robot moves only after you type "yes".
"""
import argparse
import os
import sys
import time

import numpy as np

MAX_DIST = 0.20        # m, refuse anything bigger
MAX_SPEED = 0.05       # m/s peak speed of the min-jerk profile


def errors_text(errors):
    if errors is None:
        return ""
    return ", ".join(n for n in dir(errors) if not n.startswith("_") and getattr(errors, n, False) is True)


def mode_name(state):
    return str(getattr(state, "robot_mode", "")).rsplit(".", 1)[-1]


def as_T(flat):
    a = np.asarray(flat, float).ravel()
    return a.reshape(4, 4, order="F")                       # libfranka: column-major


def move(robot, plf, axis, dist, duration):
    """One straight min-jerk move of `dist` m along base `axis` (0 = x, 1 = y, 2 = z)."""
    st = {"t": 0.0}
    ctrl = robot.start_cartesian_pose_control(plf.ControllerMode.CartesianImpedance)
    while True:
        state, period = ctrl.readOnce()
        st["t"] += period.to_sec()
        if "T0" not in st:
            st["T0"] = as_T(state.O_T_EE_c)                  # start exactly at the last commanded pose
        s = min(st["t"] / duration, 1.0)
        mj = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        T = st["T0"].copy()
        T[axis, 3] += mj * dist
        cmd = plf.CartesianPose(T.reshape(-1, order="F").tolist())
        cmd.motion_finished = s >= 1.0
        ctrl.writeOnce(cmd)
        if cmd.motion_finished:
            return state


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default="172.16.0.2")
    p.add_argument("--dx", type=float, default=0.05, help="distance in m (default 0.05, max 0.20)")
    p.add_argument("--axis", choices="xyz", default="x", help="robot base axis (default x)")
    p.add_argument("--no-back", action="store_true", help="do not move back to the start")
    p.add_argument("--yes", action="store_true", help="do not ask before moving")
    a = p.parse_args()
    if abs(a.dx) > MAX_DIST:
        sys.exit(f"--dx {a.dx} m is more than {MAX_DIST} m: refused.")
    axis = "xyz".index(a.axis)
    duration = max(1.5, 1.875 * abs(a.dx) / MAX_SPEED)     # min-jerk peak speed = 1.875 x average

    import pylibfranka as plf
    rt = "PREEMPT_RT" in os.uname().version
    print(f"Kernel {'PREEMPT_RT' if rt else 'NOT real-time: the loop may break off (use the lab PC)'}")
    robot = plf.Robot(a.ip, plf.RealtimeConfig.kEnforce if rt else plf.RealtimeConfig.kIgnore)
    # Franka's example defaults for collision detection and the internal impedance
    robot.set_collision_behavior([20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0], [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0],
                                 [20.0, 20.0, 20.0, 25.0, 25.0, 25.0], [20.0, 20.0, 20.0, 25.0, 25.0, 25.0])
    robot.set_joint_impedance([3000.0, 3000.0, 3000.0, 2500.0, 2500.0, 2000.0, 2000.0])
    robot.set_cartesian_impedance([3000.0, 3000.0, 3000.0, 300.0, 300.0, 300.0])

    s = robot.read_once()
    if mode_name(s) == "Reflex":
        print(f"Robot is in Reflex after its last motion: {errors_text(s.last_motion_errors) or 'no reason given'}")
        robot.automatic_error_recovery()
        s = robot.read_once()
        print(f"Recovered, mode now {mode_name(s)}")
    T = as_T(s.O_T_EE)
    print(f"Mode {mode_name(s)}. Hand (EE as set in Desk) at x {T[0, 3]:.3f}, y {T[1, 3]:.3f}, z {T[2, 3]:.3f} m.")
    print(f"Plan: {a.dx * 100:+.1f} cm along base {a.axis} in {duration:.1f} s"
          + ("" if a.no_back else f", then back in {duration:.1f} s") + f" (peak {MAX_SPEED * 100:.0f} cm/s).")
    if not a.yes and input("Hand on the external stop? Type yes to move: ").strip().lower() != "yes":
        print("Not moved.")
        return

    try:
        t0 = time.time()
        move(robot, plf, axis, a.dx, duration)
        if not a.no_back:
            time.sleep(0.5)
            move(robot, plf, axis, -a.dx, duration)
        s = robot.read_once()
        T1 = as_T(s.O_T_EE)
        print(f"Done in {time.time() - t0:.1f} s. Hand now at x {T1[0, 3]:.3f}, y {T1[1, 3]:.3f}, z {T1[2, 3]:.3f} m "
              f"(moved {(T1[:3, 3] - T[:3, 3])[axis] * 100:+.2f} cm along {a.axis}).")
        sr = getattr(s, "control_command_success_rate", None)
        if sr is not None:
            print(f"control_command_success_rate {sr:.3f}" + ("  <-- below 0.95: loop too slow" if sr < 0.95 else ""))
    except Exception as e:                                   # noqa: BLE001
        print(f"\nMOTION STOPPED: {type(e).__name__}: {e}")
        try:
            s = robot.read_once()
            print(f"robot mode {mode_name(s)}, reason: {errors_text(s.last_motion_errors) or 'none given'}")
            robot.automatic_error_recovery()
            print("error recovery done")
        except Exception as e2:                              # noqa: BLE001
            print(f"recovery failed ({e2}): use Desk")
        sys.exit(1)


if __name__ == "__main__":
    main()
