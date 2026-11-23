"""Vision -> eraser grid -> wipe -> check, in MuJoCo with the wrist camera.

    python run_vision.py              # 3D viewer
    python run_vision.py --headless   # fast
    python run_vision.py --seed 3     # another scribble

Where the ink is comes ONLY from the photo (EraseBot vision: erasebot/vision/ink_grid.py).
The sim's own ink map is used just to score the result. Saves to logs/vision/:
    1_home.png    photo from the home (photo) pose, before wiping
    2_grid.png    rectified board: ink, its bounding box, the padded eraser grid (0/1), pad sweeps
    3_check.png   photo from the home pose after the first wipe
    3_check_grid.png  the same grid evaluated on the check photo (what would be wiped again)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "erasebot"))          # EraseBot vision (the team's vision part)

import cv2                                                   # noqa: E402
from erasebot.board import BoardGeometry                     # noqa: E402
from erasebot.contracts import CameraFrame                   # noqa: E402
from erasebot.pipeline import analyse                        # noqa: E402
from erasebot.vision.ink_grid import BoxGridCompressor, DarkInkDetector, draw_grid, row_sweeps  # noqa: E402
from erasebot.trajectory import plan_erase_path                         # noqa: E402

import config as C                                           # noqa: E402
from board import Board                                      # noqa: E402
from control_loop import Safety                              # noqa: E402
from run_camera import move, take_photo                      # noqa: E402
from sim_camera import WristCamera                           # noqa: E402
from sim_robot import MuJoCoRobot, viewer_tick               # noqa: E402
from trajectory import board_plan                            # noqa: E402

OUT = HERE / "logs" / "vision"
PX_PER_MM = 2.0


def look(robot, cam, board, height, on_tick, name):
    """Go to the home (photo) pose, take a photo, return it as an EraseBot CameraFrame."""
    ph = take_photo(robot, cam, board, height, on_tick, OUT / name)
    if ph is None:
        raise SystemExit("could not reach the home pose")
    return CameraFrame(ph.image, ph.stamp, ph.K, ph.dist, ph.T_base_camera, source="mujoco")


def save(name, rgb):
    cv2.imwrite(str(OUT / name), np.ascontiguousarray(rgb[:, :, ::-1]))
    print(f"saved {OUT / name}")


def truth_covered(robot, geo, grid):
    """Share of the sim's real ink pixels that lie in a cell marked 1 (did vision miss any ink?)."""
    rows, cols = np.nonzero(robot.ink)
    if rows.size == 0:
        return 1.0
    ppm = C.BOARD_TEX_PX_PER_MM * 1000.0
    u0, _, _, v1 = robot.tex_extent
    u, v = u0 + (cols + 0.5) / ppm, v1 - (rows + 0.5) / ppm
    x, y = geo.from_drawing(u, v)                              # UI mm
    c = np.floor((x - grid.origin_mm[0]) / grid.cell_mm).astype(int)
    r = np.floor((y - grid.origin_mm[1]) / grid.cell_mm).astype(int)
    occ = grid.occupied
    inside = (r >= 0) & (r < occ.shape[0]) & (c >= 0) & (c < occ.shape[1])
    hit = np.zeros(rows.size, bool)
    hit[inside] = occ[r[inside], c[inside]]
    return float(hit.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib", default=str(C.SIM_BOARD_YAML))
    p.add_argument("--height", type=float, default=C.CAM_LOOK_HEIGHT, help="home pose: camera above the board (m)")
    p.add_argument("--seed", type=int, default=0, help="which scribble")
    p.add_argument("--margin", type=float, default=5.0, help="position margin per side (mm): cell = width - 2 x margin")
    p.add_argument("--force", type=float, default=C.CONTACT_FORCE)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    board = Board.load(a.calib)
    geo = BoardGeometry.from_calibration(a.calib)               # same board, EraseBot's UI frame (mm)
    robot = MuJoCoRobot(board)
    cam = WristCamera(robot)
    robot.scribble(seed=a.seed)
    eraser_mm = C.PAD_CONTACT_WIDTH * 1000
    detector, compressor = DarkInkDetector(), BoxGridCompressor(margin_mm=a.margin)

    on_tick, viewer = None, None
    if not a.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        on_tick = viewer_tick(robot, viewer)
    try:
        # 1. home photo
        frame = look(robot, cam, board, a.height, on_tick, "1_home")

        # 2. ink -> bounding box -> padded grid of eraser cells -> sweeps
        res = analyse(frame, geo, detector, compressor, eraser_mm, PX_PER_MM)
        grid = res.grid
        if grid.occupied.size == 0:
            print("no ink found")
            return
        sweeps = row_sweeps(grid)
        rows, cols = grid.occupied.shape
        print(f"grid: {cols} x {rows} cells of {grid.cell_mm:.0f} mm (eraser {eraser_mm:.0f} mm), "
              f"{int(grid.occupied.sum())} cells = 1, {len(sweeps)} sweeps; "
              f"real ink inside cells = 1: {truth_covered(robot, geo, grid):.1%}")

        # Your EraseBot trajectory: shortest ordered visit of every dirty grid cell.
        cell_path = plan_erase_path(grid.occupied)
        pts_mm = [(grid.origin_mm[0] + (i + 0.5) * grid.cell_mm,
                   grid.origin_mm[1] + (j + 0.5) * grid.cell_mm)
                  for i, j in cell_path]
        sweeps = list(zip(pts_mm[:-1], pts_mm[1:]))
        if len(pts_mm) == 1:
            sweeps = [(pts_mm[0], pts_mm[0])]

        save("2_grid.png", draw_grid(res.view.image, res.view.mask, PX_PER_MM, grid, sweeps,
                                     title=f"{cols} x {rows} cells, {grid.cell_mm:.0f} mm"))

        # 3. wipe the planned cell path (pad stays pressed between consecutive points)
        pts = [geo.to_drawing(*pt) for pt in pts_mm]
        u = [q[0] for q in pts]
        v = [q[1] for q in pts]
        s = robot.read_state()
        plan = board_plan(board, s.ee_pos, s.ee_rot, "wipe", push=a.force, pts=pts)
        safety = Safety(board, u_range=(min(u), max(u)), v_range=(min(v), max(v)))
        ink0 = robot.ink_fraction(*_uv_box(geo, grid))
        print(f"wiping {len(cell_path)} planned cells ({plan.duration:.1f} s)")
        reason = move(robot, plan, board, on_tick, safety=safety)
        print(f"wipe: {reason}")
        if reason != "done":
            return

        # 4. back home, check photo, evaluate the SAME grid on it
        frame2 = look(robot, cam, board, a.height, on_tick, "3_check")
        res2 = analyse(frame2, geo, detector, compressor, eraser_mm, PX_PER_MM)
        left = compressor.occupancy(res2.view.mask, PX_PER_MM, grid)
        save("3_check_grid.png", draw_grid(res2.view.image, res2.view.mask, PX_PER_MM, grid,
                                           row_sweeps(grid, left), occupied=left,
                                           title=f"check: {int(left.sum())} cells still = 1"))
        print(f"check: {int(left.sum())} of {int(grid.occupied.sum())} cells still have ink "
              f"(sim truth in the grid area: {ink0:.2%} -> {robot.ink_fraction(*_uv_box(geo, grid)):.2%})")
    finally:
        if viewer is not None:
            viewer.close()
        cam.close()


def _uv_box(geo, grid):
    """Grid area as (u_range, v_range) in the drawing frame (m)."""
    rows, cols = grid.occupied.shape
    x0, y0 = grid.origin_mm
    x1, y1 = x0 + cols * grid.cell_mm, y0 + rows * grid.cell_mm
    (ua, va), (ub, vb) = geo.to_drawing(x0, y1), geo.to_drawing(x1, y0)
    return (float(ua), float(ub)), (float(va), float(vb))


if __name__ == "__main__":
    main()
