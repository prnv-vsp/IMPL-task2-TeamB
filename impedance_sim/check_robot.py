"""Pre-flight check on the real FR3. READS ONLY, NEVER MOVES THE ROBOT.

    python check_robot.py --ip IP [--calib CALIB] [--guide-test]

1. Connects, prints what pylibfranka actually returns (types/shapes), and
   checks our layout conversion (transform must be a valid rigid transform).
2. Where is the pad? Tool axis? (Desk must have the Franka Hand as EE.)
3. With --calib: pad height above the board and (u, v) on it.
4. With --guide-test: you move the arm BY HAND (guiding mode) for 10 s while
   we compare  J * dq  against the measured pad velocity. A mismatch means the
   Jacobian layout or the EE point (set_EE) is wrong -> do not run the controller.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip")
    p.add_argument("--calib")
    p.add_argument("--guide-test", action="store_true")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--fake-robot", action="store_true", help="TEST ONLY (MuJoCo fake)")
    a = p.parse_args()
    if a.fake_robot:
        sys.path.insert(0, str(HERE / "tests" / "fake_pylibfranka"))
        a.ip = a.ip or "fake"
    if not a.ip:
        p.error("--ip is required")

    import config as C
    from board import Board
    from franka_robot import FrankaRobot

    ok = True
    print("1) connect + raw data")
    robot = FrankaRobot(a.ip)
    raw = robot.robot.read_once()
    for name in ("q", "dq", "O_T_EE", "O_F_ext_hat_K"):
        v = getattr(raw, name)
        print(f"   state.{name:14s} type {type(v).__name__:8s} shape {np.shape(v)}")
    J_raw = robot.model.zero_jacobian(raw)
    print(f"   model.zero_jacobian  type {type(J_raw).__name__:8s} shape {np.shape(J_raw)}")
    print(f"   model.coriolis       shape {np.shape(robot.model.coriolis(raw))}")
    try:
        s = robot.read_once()
        print("   layout conversion OK (O_T_EE is a valid rigid transform)")
    except ValueError as e:
        print(f"   LAYOUT PROBLEM: {e}")
        sys.exit(1)

    print("\n2) tool")
    tool_z = s.ee_rot[:, 2]
    print(f"   pad position (base): {np.round(s.ee_pos, 4)} m")
    print(f"   tool axis (should point DOWN, ~[0 0 -1] when the duster faces the board): {np.round(tool_z, 3)}")
    from franka_robot import tool_load
    mass, com, _ = tool_load()
    print(f"   configured: pad {C.DUSTER_PAD_BELOW_TCP * 1000:.0f} mm below hand TCP, load {mass:.3f} kg "
          f"(duster {C.DUSTER_MASS}{f' + camera {C.CAMERA_MASS}' if C.CAMERA_ON_HAND else ''}) "
          f"at {np.round(com * 1000)} mm from the flange  (MEASURE)")
    F = np.asarray(raw.O_F_ext_hat_K, float).ravel()
    print(f"   external force estimate now: {np.round(F[:3], 1)} N  "
          f"(should be ~0 if nothing touches the tool; else tool mass/load is off)")
    if np.linalg.norm(F[:3]) > 5:
        print("   WARNING: > 5 N with nothing touching -> check DUSTER_MASS / CAMERA_MASS / Desk end effector")
        ok = False

    if a.calib:
        b = Board.load(a.calib)
        u, v, h = b.to_board(s.ee_pos)
        print(f"\n3) board ({a.calib}, {b.method})")
        print(f"   pad is {h * 1000:.0f} mm above the board, at u={u:.3f} v={v:.3f} m "
              f"(wipe area u {C.WIPE_U}, v {C.WIPE_V})")
        print(f"   tool axis vs. board normal: "
              f"{np.degrees(np.arccos(np.clip(-tool_z @ b.normal, -1, 1))):.1f} deg")
        for w in b.warnings():
            print(f"   WARNING: {w}")

    if a.guide_test and a.fake_robot:
        print("\n4) Jacobian test skipped on the fake robot (nobody can guide it); "
              "tests/test_all.py checks the Jacobian numerically instead.")
    elif a.guide_test:
        print(f"\n4) Jacobian test: put the robot in guiding mode and MOVE THE ARM BY HAND "
              f"for {a.seconds:.0f} s (all directions, also rotate the wrist).")
        input("   press Enter, then start moving ... ")
        pos, vel, ts = [], [], []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < a.seconds:
            st = robot.read_once()
            ts.append(time.perf_counter())
            pos.append(st.ee_pos)
            vel.append(st.jacobian[:3] @ st.dq)
        pos, vel, ts = map(np.array, (pos, vel, ts))
        fd = np.gradient(pos, ts, axis=0)
        moving = np.linalg.norm(fd, axis=1) > 0.02
        if moving.sum() < 50:
            print("   not enough motion recorded; move faster / longer")
            ok = False
        else:
            err = np.linalg.norm(vel[moving] - fd[moving], axis=1)
            rel = err.mean() / np.linalg.norm(fd[moving], axis=1).mean()
            print(f"   J*dq vs. measured pad velocity: mean mismatch {100 * rel:.0f}% "
                  f"over {moving.sum()} samples")
            if rel > 0.2:
                print("   PROBLEM: Jacobian does not match motion -> do NOT run the controller")
                ok = False

    print("\nRESULT:", "OK" if ok else "CHECK THE WARNINGS ABOVE")


if __name__ == "__main__":
    main()
