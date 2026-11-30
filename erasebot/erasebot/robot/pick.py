"""Pick a tool (the eraser) that lies free, found by the ArUco marker on its top (Yash's calibration/pick_place.py,
on our stack: no pinocchio, the robot's own Cartesian pose controller does the inverse kinematics).

Find (UI process, it owns the camera): the wrist D435 sees the marker; with the robot pose at that moment
(calibration.camera_pose) its position is known in the base frame. Yash: use only the marker's POSITION and come
straight down; the tilt solvePnP gives for a small marker is off by degrees.
    grasp point (hand TCP) = marker centre - GRASP_BELOW_MARKER along base z
    GRASP_BELOW_MARKER = 9 mm: the attachments' lip rests on the tool's top face = the marker plane, and the hand
    TCP is 103.4 - 94.4 mm below the flange than the lip (impedance_sim config, Yash's CAD).

Look closer (optional, Yash's step 2): the camera goes LOOK_HEIGHT straight above the marker; from there a 16 mm
marker's position is good to ~1 mm (from 0.4-0.5 m a few mm).

Pick (robot process): EE = hand TCP. Open the gripper -> to APPROACH above the grasp point, hand pointing down ->
straight down at DESCENT_SPEED with a force stop (something in the way: no grasp, back up) -> grasp at the tool's
width -> straight up LIFT. Every motion: Cartesian pose control, minimum-jerk lines (plans.PathPlan), smooth stop on
the stop button or the force limit (pose_runner.run_pose_control).
"""
from __future__ import annotations

import numpy as np

GRASP_BELOW_MARKER = 0.009     # m, hand TCP below the marker plane when grasped
APPROACH = 0.10                # m above the grasp point before going straight down
LIFT = 0.12                    # m straight up with the tool
LOOK_HEIGHT = 0.20             # m, camera above the marker for the close look
TRAVEL_SPEED = 0.08            # m/s average for the moves in the air (min-jerk peak ~0.15 m/s)
DESCENT_SPEED = 0.02           # m/s average straight down onto the tool and up
DESCENT_STOP_N = 5.0           # N: going down, stop above this (something is in the way)
LIFT_STOP_N = 20.0             # N: lifting, stop above this (the tool is caught)
REACH = 0.80                   # m from the base: further away the hand cannot come straight down
REACHED_TOL = 0.003            # m: the descent must end this close to the grasp point
HAND_TCP_BELOW_FLANGE = 0.1034
UP = np.array([0.0, 0.0, 1.0])


def hand_down(R_now) -> np.ndarray:
    """Hand orientation pointing straight down (hand z = base -z), turned about the vertical as little as possible
    from R_now (the eraser handle is round: any yaw grasps it)."""
    z = -UP
    x = np.asarray(R_now, float)[:, 0]
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def grasp_point(marker_pos, below=GRASP_BELOW_MARKER) -> np.ndarray:
    """Hand TCP position for the grasp, from the marker centre (base frame)."""
    return np.asarray(marker_pos, float) - UP * below


def look_target(marker_pos, R_now, T_hand_camera, height=LOOK_HEIGHT):
    """Hand TCP pose (pos, R) that puts the camera `height` straight above the marker, looking down.
    T_hand_camera: fr3_hand (at the flange) -> camera optical frame (calibration.T_hand_camera); the hand TCP is
    HAND_TCP_BELOW_FLANGE along hand z."""
    R = hand_down(R_now)
    cam_in_tcp = np.asarray(T_hand_camera, float)[:3, 3] - np.array([0.0, 0.0, HAND_TCP_BELOW_FLANGE])
    p_cam = np.asarray(marker_pos, float) + UP * height
    return p_cam - R @ cam_in_tcp, R


def check_reach(p, what="the grasp point"):
    if np.linalg.norm(np.asarray(p, float)[:2]) > REACH:
        raise ValueError(f"{what} is {np.linalg.norm(np.asarray(p)[:2]):.2f} m from the robot base (> {REACH} m): "
                         "move the tool closer.")


def line_plan(p0, R0, p1, R1, speed, min_t=1.0):
    from .plans import PathPlan
    plan = PathPlan(np.asarray(R0, float), np.asarray(R1, float), ramp_s=min(1.5, max(min_t, 0.5)))
    plan.line(np.asarray(p0, float), np.asarray(p1, float), speed, min_t=min_t)
    return plan


def pick(read_pose, run_line, gripper_open, gripper_grasp, p_grasp, log=print, approach=APPROACH, lift=LIFT):
    """The pick sequence. Injected (so it runs against fakes in the tests):
      read_pose() -> 4x4 commanded hand TCP pose now
      run_line(plan, max_force, what) -> reason ("done", "stopped by the user", "FORCE STOP ...")
      gripper_open(); gripper_grasp() -> (ok, width_m)
    Returns (ok, message)."""
    check_reach(p_grasp)
    T0 = read_pose()
    R = hand_down(T0[:3, :3])
    above = np.asarray(p_grasp, float) + UP * approach
    gripper_open()
    log(f"to {approach * 1000:.0f} mm above the grasp point {np.round(p_grasp, 4).tolist()}")
    r = run_line(line_plan(T0[:3, 3], T0[:3, :3], above, R, TRAVEL_SPEED, min_t=2.0), 30.0, "to above the tool")
    if r != "done":
        return False, f"not picked: {r} (on the way above the tool)"
    T = read_pose()
    r = run_line(line_plan(T[:3, 3], R, p_grasp, R, DESCENT_SPEED), DESCENT_STOP_N, "down onto the tool")
    T = read_pose()
    left = float(np.linalg.norm(T[:3, 3] - p_grasp))
    if r != "done" or left > REACHED_TOL:
        run_line(line_plan(T[:3, 3], R, above, R, DESCENT_SPEED), 30.0, "back up")
        return False, (f"not picked: {r if r != 'done' else 'did not reach the grasp point'} "
                       f"({left * 1000:.0f} mm short). Something in the way? Locate the tool again.")
    ok, width = gripper_grasp()
    log(f"grasp: fingers at {width * 1000:.1f} mm, {'held' if ok else 'NOT held'}")
    if not ok:
        gripper_open()
        run_line(line_plan(T[:3, 3], R, above, R, DESCENT_SPEED), 30.0, "back up")
        return False, f"not picked: the grasp failed (fingers at {width * 1000:.1f} mm)"
    r = run_line(line_plan(T[:3, 3], R, T[:3, 3] + UP * lift, R, DESCENT_SPEED), LIFT_STOP_N, "up with the tool")
    if r != "done":
        return False, f"grasped, but lifting stopped: {r}"
    return True, "picked"


def move_to(read_pose, run_line, p, R, what="to the look pose"):
    """One move of the hand TCP to (p, R) in the air (Look closer)."""
    check_reach(p, "the look pose")
    T0 = read_pose()
    r = run_line(line_plan(T0[:3, 3], T0[:3, :3], p, R, TRAVEL_SPEED, min_t=2.0), 30.0, what)
    return r == "done", r
