"""Franka Hand commands (real robot, or the fake one for testing).

    python gripper.py --ip IP status
    python gripper.py --ip IP home            # after power-on: fingers fully open + close once
    python gripper.py --ip IP open            # 40 mm, enough to put the duster handle in
    python gripper.py --ip IP grasp           # close on the duster handle (GRIP_WIDTH, GRIP_FORCE)

Put the duster handle into the attachments' V with its end against the lip,
then grasp. The gripper is a separate connection from the arm, so this can be
run while nothing else is connected or between runs of run_real.py.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPEN_WIDTH = 0.040
SPEED = 0.02                     # m/s


def grasp_ok(state, C):
    return state.is_grasped and abs(state.width - C.GRIP_WIDTH) <= C.GRIP_EPSILON


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["status", "home", "open", "grasp"])
    p.add_argument("--ip")
    p.add_argument("--width", type=float, help="override the open / grasp width (m)")
    p.add_argument("--force", type=float, help="override GRIP_FORCE (N)")
    p.add_argument("--fake-robot", action="store_true", help="TEST ONLY (MuJoCo fake)")
    a = p.parse_args()
    if a.fake_robot:
        sys.path.insert(0, str(HERE / "tests" / "fake_pylibfranka"))
        a.ip = a.ip or "fake"
    if not a.ip:
        p.error("--ip is required")

    import config as C
    import pylibfranka as plf
    g = plf.Gripper(a.ip)
    if a.action == "home":
        print("homing:", g.homing())
    elif a.action == "open":
        print("open:", g.move(a.width or OPEN_WIDTH, SPEED))
    elif a.action == "grasp":
        width, force = a.width or C.GRIP_WIDTH, a.force or C.GRIP_FORCE
        ok = g.grasp(width, SPEED, force, C.GRIP_EPSILON, C.GRIP_EPSILON)
        print(f"grasp {width * 1000:.1f} mm +- {C.GRIP_EPSILON * 1000:.0f} mm at {force:.0f} N:",
              "OK" if ok else "FAILED (nothing held, or a different width: check the duster sits in the V)")
    s = g.read_once()
    print(f"width {s.width * 1000:.1f} mm (max {s.max_width * 1000:.0f}), grasped: {s.is_grasped}"
          + ("  -> duster held" if grasp_ok(s, C) else ""))


if __name__ == "__main__":
    main()
