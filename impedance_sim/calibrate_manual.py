"""BACKUP board calibration: touch 4 corners with the pad (no camera needed).

    python calibrate_manual.py --ip IP [--out calib/board_manual.yaml] [--compare CAM.yaml]

The robot does NOT move by itself. You put it in guiding mode (Desk or the
buttons on the arm) and place the duster pad FLAT on the board at each corner:

        3 ---- 2
        |      |        corner 0 = origin, 0 -> 1 = drawing x,
        0 ---- 1        0 -> 3 = drawing y (same convention as the camera calibration)

Writes the same YAML format as Yash's camera calibration (T_base_drawing, ...).
With --compare it reports how far the two calibrations disagree. A constant
height difference usually means DUSTER_PAD_BELOW_TCP (config.py) is off.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STILL_MM = 0.5          # pad must move less than this while sampling


def capture(robot, n=200):
    """Average n samples of the pad pose; returns (pos, tool_z, spread_mm)."""
    P, Z = [], []
    for _ in range(n):
        s = robot.read_once()
        P.append(s.ee_pos)
        Z.append(s.ee_rot[:, 2])
        time.sleep(0.001)
    P, Z = np.array(P), np.array(Z)
    spread = np.linalg.norm(P - P.mean(0), axis=1).max() * 1000
    z = Z.mean(0)
    return P.mean(0), z / np.linalg.norm(z), spread


def calibrate(points, tool_axes):
    """Pure function (tested): 4 touched points + tool axes -> board frame + checks."""
    from board import fit_plane, frame_from_corners
    P = np.asarray(points, float)
    n, d, res = fit_plane(P)
    zmean = np.mean(tool_axes, axis=0)
    if n @ zmean > 0:                      # tool z points INTO the board, normal points out
        n, d = -n, -d
    T = frame_from_corners(P, n)
    msgs = []
    if np.abs(res).max() > 0.002:
        msgs.append(f"WARNING: a point is {np.abs(res).max() * 1000:.1f} mm off the fitted plane "
                    "(board not flat, or the pad was not flat / pressed differently)")
    for i, z in enumerate(tool_axes):
        ang = np.degrees(np.arccos(np.clip(-z @ n, -1, 1)))
        if ang > 3:
            msgs.append(f"WARNING: at corner {i} the tool was {ang:.1f} deg from the board normal "
                        "(pad not flat on the board?)")
    local = (P - T[:3, 3]) @ T[:3, :3]
    if not (local[3, 1] > 0 and local[2, 0] > 0 and local[2, 1] > 0):
        msgs.append("ERROR: corners not in the order 0-1-2-3 shown in the diagram")
    return n, d, res, T, msgs, local


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip")
    p.add_argument("--out", default=str(HERE / "calib" / "board_manual.yaml"))
    p.add_argument("--compare", help="another calibration YAML (e.g. the camera one)")
    p.add_argument("--fake-robot", action="store_true", help="TEST ONLY (MuJoCo fake)")
    a = p.parse_args()
    if a.fake_robot:
        sys.path.insert(0, str(HERE / "tests" / "fake_pylibfranka"))
        a.ip = a.ip or "fake"
    if not a.ip:
        p.error("--ip is required")

    import config as C
    from board import Board, compare, save_yaml
    from franka_robot import FrankaRobot

    robot = FrankaRobot(a.ip)                 # sets EE (pad) + load; no motion
    print(__doc__.split("Writes")[0])
    print(f"Using pad offset {C.DUSTER_PAD_BELOW_TCP * 1000:.0f} mm below the hand TCP (config.py).")
    points, axes = [], []
    for i in range(4):
        while True:
            input(f"\nCorner {i}: place the pad FLAT on the board, let go / hold still, press Enter ")
            pos, z, spread = capture(robot)
            if spread > STILL_MM:
                print(f"  moved {spread:.1f} mm while sampling -> hold still and try again")
                continue
            print(f"  corner {i}: {np.round(pos, 4)} m  (tool axis {np.round(z, 3)})")
            points.append(pos)
            axes.append(z)
            break

    n, d, res, T, msgs, local = calibrate(points, axes)
    print("\nplane normal", np.round(n, 4), "| residuals (mm)", np.round(res * 1000, 2))
    print(f"board size: 0->1 {np.linalg.norm(local[1, :2]) * 100:.1f} cm, "
          f"0->3 {np.linalg.norm(local[3, :2]) * 100:.1f} cm")
    for m in msgs:
        print(m)
    if any(m.startswith("ERROR") for m in msgs):
        sys.exit("not saved")
    save_yaml(a.out, points, n, d, res, T, "manual: pad touched at 4 corners",
              extra={"pad_below_tcp_used": C.DUSTER_PAD_BELOW_TCP})
    print(f"saved {a.out}")

    if a.compare:
        other = Board.load(a.compare)
        ang, rows = compare(Board(T), other, C.WIPE_U, C.WIPE_V)
        print(f"\ncompared with {a.compare}: normals differ by {ang:.2f} deg")
        for u, v, dh in rows:
            print(f"  wipe-area corner u={u:.3f} v={v:.3f}: other board is {dh:+.1f} mm "
                  f"{'above' if dh < 0 else 'below'} this one")
        mean = np.mean([r[2] for r in rows])
        print(f"  mean height difference {mean:+.1f} mm -> if consistent everywhere, suspect "
              "DUSTER_PAD_BELOW_TCP (or the camera's depth); if it varies, a tilt error.")


if __name__ == "__main__":
    main()
