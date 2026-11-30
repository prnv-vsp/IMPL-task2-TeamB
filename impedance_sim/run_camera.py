"""Wrist-camera photo in MuJoCo: drive the arm (same impedance controller) to a pose
where the hand camera looks down at the board, take a photo, check the ArUco markers.

    python run_camera.py                  # 3D viewer, saves logs/wrist_cam.png + .yaml
    python run_camera.py --headless       # no viewer, fast
    python run_camera.py --height 0.45    # camera closer to the board
    python run_camera.py --ink            # scribble ink on the board first
    python run_camera.py --wipe           # ink, photo, wipe it off, photo again
                                          #   -> logs/wrist_cam_before.png / _after.png
"""
import argparse
from pathlib import Path

import numpy as np

import config as C
from board import Board
from control_loop import run
from impedance import CartesianImpedance
from sim_camera import WristCamera, look_pose, marker_check, save_photo
from sim_robot import MuJoCoRobot, viewer_tick
from trajectory import Plan, board_plan

LOG_DIR = Path(__file__).parent / "logs"


def photo_plan(board, cam, s0, height):
    pos, R = look_pose(board, cam, s0.ee_rot, height)
    plan = Plan(s0.ee_rot, R).line(s0.ee_pos, pos, C.TRAVEL_SPEED, min_t=2.0).wait(pos, 1.0)
    return plan, pos


def move(robot, plan, board, on_tick, spring=True, safety=None):
    s = robot.read_state()
    _, reason = run(robot, plan, CartesianImpedance(s.q), board, spring=spring, safety=safety, on_tick=on_tick)
    return reason


def take_photo(robot, cam, board, height, on_tick, out):
    plan, target = photo_plan(board, cam, robot.read_state(), height)
    print(f"moving to photo pose {np.round(target, 3)} ({plan.duration:.1f} s)")
    reason = move(robot, plan, board, on_tick)
    print(f"move: {reason}")
    photo = cam.photo(robot.ink)
    save_photo(photo, out)
    print(f"photo: {Path(out).with_suffix('.png')}  (+ .yaml with K and T_base_camera)")
    try:
        errors, _ = marker_check(photo, board)
        print(f"markers found: {sorted(errors)} of [0, 1, 2, 3]; "
              f"centre vs. projection: {', '.join(f'{i}: {e:.1f} px' for i, e in sorted(errors.items()))}")
    except ImportError:
        print("(install opencv-python to check the ArUco markers)")
    return photo if reason == "done" else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib", default=str(C.SIM_BOARD_YAML))
    p.add_argument("--height", type=float, default=C.CAM_LOOK_HEIGHT, help="camera above the board (m)")
    p.add_argument("--out", default=str(LOG_DIR / "wrist_cam"))
    p.add_argument("--ink", action="store_true", help="scribble ink on the board first")
    p.add_argument("--wipe", action="store_true", help="ink, photo, wipe, photo (implies --ink)")
    p.add_argument("--seed", type=int, default=0, help="which scribble")
    p.add_argument("--force", type=float, default=C.CONTACT_FORCE)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()

    board = Board.load(a.calib)
    robot = MuJoCoRobot(board)
    cam = WristCamera(robot.model, robot.data)
    if a.ink or a.wipe:
        robot.scribble(seed=a.seed)
        print(f"ink: {robot.ink_fraction():.1%} of the wipe area")

    on_tick, viewer = None, None
    if not a.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        on_tick = viewer_tick(robot, viewer)

    try:
        out = Path(a.out)
        if not a.wipe:
            take_photo(robot, cam, board, a.height, on_tick, out)
            return
        before = robot.ink_fraction()
        if not take_photo(robot, cam, board, a.height, on_tick, out.with_name(out.name + "_before")):
            return
        s = robot.read_state()
        plan = board_plan(board, s.ee_pos, s.ee_rot, "wipe", push=a.force)
        print(f"wiping ({plan.duration:.1f} s)")
        reason = move(robot, plan, board, on_tick)
        print(f"wipe: {reason}")
        if reason != "done":
            return
        take_photo(robot, cam, board, a.height, on_tick, out.with_name(out.name + "_after"))
        after = robot.ink_fraction()
        print(f"ink in the wipe area: {before:.2%} -> {after:.2%} "
              f"({0 if before == 0 else 100 * (1 - after / before):.1f} % removed)")
    finally:
        if viewer is not None:
            viewer.close()
        cam.close()


if __name__ == "__main__":
    main()
