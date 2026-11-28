#!/usr/bin/env python3
"""Occupancy map of the ink on the board from the wrist D435 (after drawing, before wiping).

  1. Moves the arm from where it is to the HOME pose, where the camera sees the whole board:
     the master view saved in the board calibration file (`master_view_joints`, written by
     calibration_real.py), or --home. Joint position move (min-jerk, slow, asks first), checked
     in the robot model not to touch the board. If the straight way would, the tool is first
     lifted --lift along the board normal.
  2. Takes --frames colour frames, converts them to grey, and keeps the per-pixel median.
  3. Finds the 4 board markers (ArUco DICT_4X4_50, ids 0..3). A homography from their centres
     to their board (u, v) from the calibration gives the rectified grey board, --px-per-mm.
  4. Ink = pixels more than --contrast grey levels darker than the local board (morphological
     closing over --background-mm: Zhenghao's DarkInkDetector). The marker squares (+5 mm) and
     specks under --min-blob-mm2 are dropped.
  5. Grid over the whole board (marker centre to marker centre), square cells of
     --track - 2 x --margin (30 - 2 x 2.5 = 25 mm: a duster pad landing up to 2.5 mm off a cell
     centre still covers the whole cell), centred so the overhang is even.
       1  = the cell holds at least --min-ink-px ink pixels
       0  = no ink
      -1  = unknown: more than 20 % of the cell is not seen (out of the image, or hidden by the
            tool: the tool is projected into the image from the URDF camera mount and --tool)
  6. Prints the map and saves <out>.yaml (map, cell centres in board and base frame) and
     <out>.png (rectified board, ink red, 1 green, -1 grey). build_map() returns it to callers.

Board frame = the calibration's drawing frame: origin marker 0, u -> marker 1, v -> marker 3.
The map reads like the board seen from above with marker 3 top-left:
row 0 = the marker 3-2 edge (largest v), col 0 = the marker 3-0 edge (smallest u).
     3 ---- 2
     |      |
     0 ---- 1

Real robot (pylibfranka + pyrealsense2; Desk: FCI on; asks before moving):
  source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
  python3 occ_map.py --ip 172.16.0.2 --board board_calibration.yaml --tool pen
MuJoCo (fake pylibfranka; FAKE_FRANKA_INK writes that text on the sim board; FAKE_FRANKA_VIEW=1 viewer):
  PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH FAKE_FRANKA_TOOL=pen FAKE_FRANKA_INK=IMPL \\
      python3 occ_map.py --ip fake --board ../impedance_sim/calib/sim_board.yaml --tool pen
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

MARKER_IDS = (0, 1, 2, 3)
MARKER_MM = 50.0              # black square of the board markers
MARKER_PAD_MM = 5.0           # ignored around each marker
EDGE_PX = 15                  # markers with a corner this close to the image edge are not trusted
UNSEEN_MAX = 0.2              # a cell with more than this share unseen is unknown (-1)
LIP_ABOVE_TCP = 0.009         # m: the tools start at the attachments' lip, 9 mm above the hand TCP
TOOLS = {'pen': (0.150, 0.015), 'duster': (0.031, 0.025), 'none': (0.0, 0.0)}   # (below TCP, radius) m


# ----------------------------------------------------------------------------- board file
def load_board(path):
    """-> (T_base_drawing 4x4, corners (4, 3) base, corners (4, 2) board u v, home joints or None)."""
    import yaml
    with open(path) as f:
        y = yaml.safe_load(f)
    if 'T_base_drawing' not in y:
        sys.exit(f'{path}: no T_base_drawing (not a board calibration file?)')
    T = np.array(y['T_base_drawing'], float)
    src = y['board']['corners'] if 'board' in y else y.get('marker_centres_base')
    if src is None:
        sys.exit(f'{path}: no board corners')
    corners = np.array([src[i] if i in src else src[str(i)] for i in MARKER_IDS], float)
    uv = (corners - T[:3, 3]) @ T[:3, :3]
    home = y.get('master_view_joints')
    return T, corners, uv[:, :2], None if home is None else np.array(home, float)


# ----------------------------------------------------------------------------- image -> map
def marker_centres(gray):
    """{id: centre px} of the board markers fully in view. Centre = crossing of the diagonals
    (the true centre under perspective, unlike the mean of the corners)."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    h, w = gray.shape
    out = {}
    for c, i in zip(corners, [] if ids is None else ids.ravel()):
        c = c.reshape(4, 2).astype(float)
        if int(i) not in MARKER_IDS or np.any(c < EDGE_PX) or np.any(c[:, 0] > w - EDGE_PX) \
                or np.any(c[:, 1] > h - EDGE_PX):
            continue
        a, b = c[2] - c[0], c[3] - c[1]                       # p0 + s a = p1 + t b
        s = np.linalg.solve(np.c_[a, -b], c[1] - c[0])[0]
        out[int(i)] = c[0] + s * a
    return out


def grid_layout(uv, cell_mm):
    """Cells over the box of the 4 marker centres, overhang split evenly.
    -> (u_left, v_top) in m, rows, cols."""
    cell = cell_mm / 1000
    (u0, v0), (u1, v1) = uv.min(0), uv.max(0)
    cols, rows = math.ceil((u1 - u0) / cell - 1e-9), math.ceil((v1 - v0) / cell - 1e-9)
    return (u0 - (cols * cell - (u1 - u0)) / 2, v1 + (rows * cell - (v1 - v0)) / 2), rows, cols


def tool_mask(shape, K, T_hand_cam, tool, length, radius, margin_px=10):
    """Image pixels the tool hides: its cylinder (radius, from the lip to `length` below the hand
    TCP, along hand z) projected with K. The tool is fixed to the hand like the camera, so this
    does not depend on the arm pose."""
    hidden = np.zeros(shape, np.uint8)
    if tool == 'none' or length <= 0:
        return hidden.astype(bool)
    tcp = 0.1034                                           # hand TCP on hand z (Franka Hand)
    Ti = np.linalg.inv(T_hand_cam)
    f = K[0, 0]
    for z in np.arange(tcp - LIP_ABOVE_TCP, tcp + length + 1e-9, 0.002):
        p = Ti[:3, :3] @ np.array([0.0, 0.0, z]) + Ti[:3, 3]           # in the camera frame
        if p[2] < 0.01:
            continue
        u, v = (K @ p)[:2] / p[2]
        r = radius * f / p[2] + margin_px
        if -r < u < shape[1] + r and -r < v < shape[0] + r:
            cv2.circle(hidden, (int(round(u)), int(round(v))), int(math.ceil(r)), 1, -1)
    return hidden.astype(bool)


def build_map(gray, uv, a, hidden=None, T_base_drawing=None):
    """Grey image -> occupancy map (dict). hidden = image pixels not to trust (tool), optional.
    Returns None with a reason if fewer than 4 markers are fully in view."""
    found = marker_centres(gray)
    if len(found) < 4:
        return None, f'markers {sorted(set(MARKER_IDS) - set(found))} not fully in view'
    cell_mm = a.track - 2 * a.margin
    (ug, vt), rows, cols = grid_layout(uv, cell_mm)
    ppm = a.px_per_mm * 1000                                # px per metre
    W, H = round(cols * cell_mm * a.px_per_mm), round(rows * cell_mm * a.px_per_mm)
    dst = np.array([[(u - ug) * ppm, (vt - v) * ppm] for u, v in uv], np.float32)
    src = np.array([found[i] for i in MARKER_IDS], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    board = cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_LINEAR)
    seen_img = np.ones(gray.shape, np.uint8)
    if hidden is not None:
        seen_img[hidden] = 0
    seen = cv2.warpPerspective(seen_img, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)

    k = int(round(a.background_mm * a.px_per_mm)) | 1
    background = cv2.morphologyEx(board, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ink = ((background.astype(np.int16) - board) > a.contrast) & seen
    half = (MARKER_MM / 2 + MARKER_PAD_MM) * a.px_per_mm
    for x, y in dst:                                        # marker squares are not ink
        ink[max(0, int(y - half)):int(y + half) + 1, max(0, int(x - half)):int(x + half) + 1] = False
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.r_[False, stats[1:, cv2.CC_STAT_AREA] >= a.min_blob_mm2 * a.px_per_mm ** 2]
    ink = keep[lab]

    xs = np.round(np.arange(cols + 1) * cell_mm * a.px_per_mm).astype(int).clip(0, W)
    ys = np.round(np.arange(rows + 1) * cell_mm * a.px_per_mm).astype(int).clip(0, H)

    def cell_sums(m):
        ii = cv2.integral(m.astype(np.uint8)).astype(np.int64)
        return (ii[np.ix_(ys[1:], xs[1:])] - ii[np.ix_(ys[:-1], xs[1:])]
                - ii[np.ix_(ys[1:], xs[:-1])] + ii[np.ix_(ys[:-1], xs[:-1])])
    area = np.outer(np.diff(ys), np.diff(xs))
    occ = np.where(cell_sums(ink) >= a.min_ink_px, 1,
                   np.where(cell_sums(~seen) > UNSEEN_MAX * area, -1, 0)).astype(int)

    c = cell_mm / 1000
    centres_uv = np.array([[[ug + (j + 0.5) * c, vt - (i + 0.5) * c] for j in range(cols)] for i in range(rows)])
    out = {'occupancy': occ, 'cell_mm': cell_mm, 'rows': rows, 'cols': cols, 'grid_origin_uv': (ug, vt),
           'centres_uv': centres_uv, 'board_gray': board, 'ink': ink, 'seen': seen, 'px_per_mm': a.px_per_mm}
    if T_base_drawing is not None:
        T = T_base_drawing
        out['centres_base'] = centres_uv @ T[:3, :2].T + T[:3, 3]      # on the board surface
    return out, 'ok'


def draw_map(res):
    """Rectified grey board (BGR) with ink red, cells 1 green, -1 grey, the grid and each cell's value."""
    s = res['px_per_mm'] * res['cell_mm']
    img = cv2.cvtColor(res['board_gray'], cv2.COLOR_GRAY2BGR)
    shade = img.copy()
    for (i, j), v in np.ndenumerate(res['occupancy']):
        if v:
            cv2.rectangle(shade, (int(j * s), int(i * s)), (int((j + 1) * s), int((i + 1) * s)),
                          (90, 200, 90) if v == 1 else (160, 160, 160), -1)
    shade[res['ink']] = (40, 40, 230)
    img = cv2.addWeighted(shade, 0.6, img, 0.4, 0)
    for j in range(res['cols'] + 1):
        cv2.line(img, (int(j * s), 0), (int(j * s), img.shape[0]), (80, 80, 80), 1)
    for i in range(res['rows'] + 1):
        cv2.line(img, (0, int(i * s)), (img.shape[1], int(i * s)), (80, 80, 80), 1)
    for (i, j), v in np.ndenumerate(res['occupancy']):
        cv2.putText(img, str(v), (int(j * s) + 3, int(i * s) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 110, 0) if v == 1 else (120, 120, 120), 1, cv2.LINE_AA)
    return img


def save(res, a, T, gray):
    import yaml
    occ = res['occupancy']
    out = {
        'frame': 'board drawing frame: origin marker 0, u -> marker 1, v -> marker 3 (m)',
        'layout': 'row 0 = marker 3-2 edge (largest v), col 0 = marker 3-0 edge (smallest u)',
        'cell_mm': float(res['cell_mm']), 'track_mm': a.track, 'margin_mm': a.margin,
        'rows': res['rows'], 'cols': res['cols'],
        'grid_top_left_uv': [float(v) for v in res['grid_origin_uv']],
        'occupancy': occ.tolist(),
        'values': '1 = ink, 0 = clean, -1 = not seen (outside the image or hidden by the tool)',
        'ink_cells': [{'row': int(i), 'col': int(j), 'uv': res['centres_uv'][i, j].tolist(),
                       'base': res['centres_base'][i, j].tolist()} for i, j in zip(*np.nonzero(occ == 1))],
        'settings': {'contrast': a.contrast, 'background_mm': a.background_mm, 'min_ink_px': a.min_ink_px,
                     'min_blob_mm2': a.min_blob_mm2, 'px_per_mm': a.px_per_mm, 'tool': a.tool},
        'board_file': os.path.abspath(a.board),
        'stamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(a.out + '.yaml', 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    cv2.imwrite(a.out + '.png', draw_map(res))
    cv2.imwrite(a.out + '_camera.png', gray)
    print(f'Saved {a.out}.yaml, {a.out}.png (map) and {a.out}_camera.png (grey camera image)')


# ----------------------------------------------------------------------------- cameras
class RealSense:
    def __init__(self, model):
        import pyrealsense2 as rs
        if not rs.context().query_devices():
            sys.exit('No RealSense camera found.')
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        prof = self.pipe.start(cfg)
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])
        self.dist = np.array(i.coeffs, float)
        import calibration_sim as cal
        Th, Tc = model.r.fk(cal.READY)                                 # any pose: the mount is fixed
        self.T_hand_cam = (Th.inverse() * Tc).homogeneous             # from the URDF (CAD mount)

    def grey_frames(self, n):
        for _ in range(30):                                            # auto exposure settles
            self.pipe.wait_for_frames()
        return [cv2.cvtColor(np.asanyarray(self.pipe.wait_for_frames().get_color_frame().get_data()),
                             cv2.COLOR_BGR2GRAY) for _ in range(n)]

    def read(self):
        """(colour BGR, None): one frame."""
        return np.asanyarray(self.pipe.wait_for_frames().get_color_frame().get_data()).copy(), None

    def close(self):
        self.pipe.stop()


class SimD435:
    """The MuJoCo wrist camera of the fake pylibfranka's world (impedance_sim/sim_camera.py)."""

    def __init__(self, world):
        import mujoco
        import config as C
        from sim_camera import WristCamera
        if getattr(world, 'wrist_cam', None) is None:                  # one renderer per process: a second
            world.wrist_cam = WristCamera(world.m, world.d)            # one in the same process renders garbage
        self.cam = world.wrist_cam
        if getattr(world, 'ink', None) is not None:
            world.ink.sync()                                           # ink as it is now
            self.cam.refresh(world.ink.tex_id)
        w, h = C.CAM_RES
        f = (h / 2) / np.tan(np.radians(C.CAM_FOVY_DEG) / 2)
        self.K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
        mujoco.mj_forward(world.m, world.d)
        d, m = world.d, world.m
        hand, cam = m.body('hand').id, m.camera('wrist_cam').id
        Th, Tc = np.eye(4), np.eye(4)
        Th[:3, :3], Th[:3, 3] = d.xmat[hand].reshape(3, 3), d.xpos[hand]
        Tc[:3, :3], Tc[:3, 3] = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1, -1]), d.cam_xpos[cam]
        self.T_hand_cam = np.linalg.inv(Th) @ Tc                       # OpenCV convention

    dist = np.zeros(5)                                                 # ideal pinhole

    def grey_frames(self, n):
        return [cv2.cvtColor(self.cam.capture(), cv2.COLOR_RGB2GRAY) for _ in range(n)]

    def read(self):
        """(colour BGR, depth in m): calibration_real.Camera.read on the sim."""
        return cv2.cvtColor(self.cam.capture(), cv2.COLOR_RGB2BGR), self.cam.capture_depth()

    def stop(self):
        self.close()

    def close(self):
        pass                                                           # shared by the world, kept open


# ----------------------------------------------------------------------------- moving home
def go_home(arm, model, q_home, normal, a):
    q0 = arm.q()
    if np.max(np.abs(q_home - q0)) < 2e-3:
        print('Already at the home pose.')
        return
    path = [q_home]
    if not model.path_clear(q0, q_home):
        T = model.tip_pose(q0)
        q_up = model.ik(T.translation + normal * a.lift, T.rotation[:, 2], q0)
        if q_up is None or not model.path_clear(q0, q_up) or not model.path_clear(q_up, q_home):
            sys.exit('The way to the home pose would hit the board (model check). Move the arm up and start again.')
        path = [q_up, q_home]
        print(f'The straight way home would touch the board: lifting the tool {a.lift*1e3:.0f} mm first.')
    print(f'Home pose: {np.round(q_home, 4).tolist()}')
    if not a.yes and input('Move to the home pose? The arm will move. [y/N] ').strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')
    for q in path:
        arm.move_joints(q, a.joint_speed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.realpath(__file__))
    ap.add_argument('--board', default=os.path.join(here, 'board_calibration.yaml'))
    ap.add_argument('--home', type=float, nargs=7, help='home joints [rad] (default: master_view_joints in --board)')
    ap.add_argument('--no-move', action='store_true', help='do not move: use the camera where the arm is')
    ap.add_argument('--tool', choices=tuple(TOOLS), default='pen', help='tool in the gripper (collision check, hidden area)')
    ap.add_argument('--tool-length', type=float, help='tool end below the hand TCP [m] (default per tool: pen 0.150, duster 0.031)')
    ap.add_argument('--track', type=float, default=30.0, help='duster track width [mm]')
    ap.add_argument('--margin', type=float, default=2.5, help='per side [mm]: cell = track - 2 x margin')
    ap.add_argument('--contrast', type=int, default=40, help='ink = this many grey levels darker than the local board')
    ap.add_argument('--background-mm', type=float, default=15.0, help='closing size for the local board brightness [mm]')
    ap.add_argument('--min-ink-px', type=int, default=4, help='ink pixels for a cell to count as 1')
    ap.add_argument('--min-blob-mm2', type=float, default=2.0, help='ink specks smaller than this are noise [mm^2]')
    ap.add_argument('--px-per-mm', type=float, default=2.0, help='rectified board resolution')
    ap.add_argument('--frames', type=int, default=10, help='frames, median per pixel')
    ap.add_argument('--lift', type=float, default=0.08, help='lift along the normal first if needed [m]')
    ap.add_argument('--joint-speed', type=float, default=0.15, help='fastest joint on the way home [rad/s]')
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--out', default=os.path.join(here, 'occ_map'), help='output path without extension')
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: do not ask before moving')
    ap.add_argument('--ip', default='172.16.0.2')
    a = ap.parse_args()
    a.reflex_force = 10.0                                    # for tcp_calibration.FrankaArm
    if a.yes and a.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')
    if a.track - 2 * a.margin <= 0:
        sys.exit('--track must be more than 2 x --margin')
    length, radius = TOOLS[a.tool]
    length = a.tool_length if a.tool_length is not None else length

    T, corners, uv, home = load_board(a.board)
    if a.home is not None:
        home = np.array(a.home, float)

    import tcp_calibration as tc
    model = tc.Model(max(length, 0.001), a.camera_side)       # robot + tool along TCP z (pen case A)
    arm = None
    if not a.no_move or a.ip == 'fake':
        arm = tc.FrankaArm(a, model)
    if not a.no_move:
        if home is None:
            sys.exit(f'No home pose: {a.board} has no master_view_joints; give --home (7 joints, rad)')
        go_home(arm, model, home, T[:3, 2], a)

    cam = SimD435(arm.robot.w) if a.ip == 'fake' else RealSense(model)
    try:
        gray = np.median(np.stack(cam.grey_frames(a.frames)), axis=0).astype(np.uint8)
        hidden = tool_mask(gray.shape, cam.K, cam.T_hand_cam, a.tool, length, radius)
    finally:
        cam.close()
    res, why = build_map(gray, uv, a, hidden, T)
    if res is None:
        cv2.imwrite(a.out + '_camera.png', gray)
        sys.exit(f'No map: {why}. Saved the grey image as {a.out}_camera.png; check the home pose.')

    occ = res['occupancy']
    print(f'\nOccupancy map: {res["rows"]} x {res["cols"]} cells of {res["cell_mm"]:.1f} mm '
          f'(track {a.track:.0f} mm - 2 x {a.margin:.1f} mm), marker 3 top-left:')
    for row in occ:
        print('  ' + ' '.join({1: '#', 0: '.', -1: '?'}[v] for v in row))
    print(f'{int((occ == 1).sum())} cells with ink, {int((occ == 0).sum())} clean, {int((occ == -1).sum())} unknown'
          + ('  <- hidden by the tool or out of view: check the home pose' if (occ == -1).any() else ''))
    save(res, a, T, gray)
    return occ


if __name__ == '__main__':
    main()
