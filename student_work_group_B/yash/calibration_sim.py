#!/usr/bin/env python3
"""Calibrate the drawing board with 4 ArUco markers seen by the wrist D435.

What it does
  1. Moves the arm so the camera is ~0.50 m above the base plane, looking down
     towards one quadrant of the table (default: front-right, where the board is).
  2. Detects ArUco markers 0..3 (DICT_4X4_50) stuck at the board's 4 corners and
     gets each marker centre in the camera frame (solvePnP, averaged over frames).
  3. Chains 3 frames to bring every centre into the robot base frame:
         base -> hand      forward kinematics of the measured joint angles
         hand -> camera    fixed, from urdf/fr3_pen_camera.urdf.xacro (the mount)
         camera -> marker  ArUco pose
  4. Fits the board plane z = a*x + b*y + c to the 4 centres by ordinary least
     squares, builds the drawing frame and prints the result.

Marker layout (IDs, seen from above):     3 ---- 2
                                          |      |      drawing x: 0 -> 1
                                          0 ---- 1      drawing y: 0 -> 3
Usage
  python3 calibration_sim.py --print-markers markers/       # 4 A4 PDFs, print at 100 %
  python3 calibration_sim.py --selftest                     # no robot: synthetic image test
  python3 calibration_sim.py --marker-size 0.150            # real robot + camera (ROS 2)
  python3 calibration_sim.py --quadrant back-right --look-at 0.1 -0.5 --no-move ...
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import cv2
import pinocchio as pin

PROJECT = os.path.dirname(os.path.realpath(__file__))
XACRO = os.path.join(PROJECT, 'urdf', 'fr3_pen_camera.urdf.xacro')

ARM_JOINTS = [f'fr3_joint{i}' for i in range(1, 8)]
READY = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
CAMERA_FRAME = 'camera_color_optical_frame'   # z = viewing direction (OpenCV convention)
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_IDS = (0, 1, 2, 3)
CAMERA_HEIGHT = 0.50          # m above the base plane
BOARD_Z_GUESS = -0.010        # m, only used to aim the camera
QUADRANTS = {'front-right': (1, -1), 'front-left': (1, 1), 'back-right': (-1, -1), 'back-left': (-1, 1)}
JOINT_MARGIN = 0.05           # rad kept away from the joint limits
MAX_JOINT_SPEED = 0.25        # rad/s for the move to the view pose
EDGE_MARGIN_PX = 15           # ignore markers with a corner this close to the image edge


# ----------------------------------------------------------------------------- model
class Robot:
    """FR3 + hand + camera mount + D435 + pen + board, loaded in Pinocchio."""

    def __init__(self, pen_case='A', camera_side=1):
        try:
            urdf = subprocess.run(['xacro', XACRO, 'hand:=true', f'pen_case:={pen_case}', f'camera_side:={camera_side}'],
                                  check=True, capture_output=True, text=True).stdout
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            sys.exit(f'Could not build the robot model with xacro:\n{getattr(e, "stderr", "") or e}\n'
                     'Did you source ROS and the Franka workspace in this terminal?\n'
                     '  source /opt/ros/humble/setup.bash\n'
                     '  source ~/franka_ros2_ws/install/setup.bash')
        self.model = pin.buildModelFromXML(urdf)
        self.data = self.model.createData()
        from ament_index_python.packages import get_package_share_directory
        pkg_dirs = [os.path.dirname(get_package_share_directory(p))
                    for p in ('franka_description', 'realsense2_description')]
        self.geom = pin.buildGeomFromUrdfString(self.model, urdf, pin.COLLISION, package_dirs=pkg_dirs)
        self.gdata = pin.GeometryData(self.geom)
        self.cam = self.model.getFrameId(CAMERA_FRAME)
        self.hand = self.model.getFrameId('fr3_hand')
        self.arm_idx = [self.model.joints[self.model.getJointId(j)].idx_q for j in ARM_JOINTS]
        lo, hi = self.model.lowerPositionLimit[self.arm_idx], self.model.upperPositionLimit[self.arm_idx]
        self.lo, self.hi = lo + JOINT_MARGIN, hi - JOINT_MARGIN

    def full_q(self, arm, fingers=0.008):
        q = pin.neutral(self.model)
        q[self.arm_idx] = arm
        for j in ('fr3_finger_joint1', 'fr3_finger_joint2'):
            if self.model.existJointName(j):
                q[self.model.joints[self.model.getJointId(j)].idx_q] = fingers
        return q

    def fk(self, arm):
        pin.framesForwardKinematics(self.model, self.data, self.full_q(arm))
        return self.data.oMf[self.hand].copy(), self.data.oMf[self.cam].copy()

    def hits_board(self, arm):
        """True if any robot part touches the board (self-collision is not checked:
        the view pose stays close to Franka's ready pose)."""
        import coal
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, self.full_q(arm))
        names = [g.name for g in self.geom.geometryObjects]
        b = [i for i, n in enumerate(names) if n.startswith('board_surface')][0]
        for i, n in enumerate(names):
            if i == b or n.startswith('fr3_link0'):
                continue
            res = coal.CollisionResult()
            coal.collide(self.geom.geometryObjects[i].geometry, self.gdata.oMg[i],
                         self.geom.geometryObjects[b].geometry, self.gdata.oMg[b],
                         coal.CollisionRequest(), res)
            if res.isCollision():
                return True
        return False

    def look_at_ik(self, cam_pos, target, seeds, image_x=None):
        """Arm angles that put the camera at cam_pos looking at target. If image_x is
        given, the image's long side (camera x) is also turned along it; otherwise the
        roll about the viewing axis is free and pulled towards the ready pose."""
        z_des = (target - cam_pos) / np.linalg.norm(target - cam_pos)
        x_des = None
        if image_x is not None:
            x_des = np.asarray(image_x, float) - z_des * (z_des @ image_x)
            x_des /= np.linalg.norm(x_des)
        best = None
        for seed in seeds:
            q = seed.copy()
            for _ in range(400):
                pin.framesForwardKinematics(self.model, self.data, self.full_q(q))
                T = self.data.oMf[self.cam]
                e_rot = np.cross(T.rotation[:, 2], z_des)
                if x_des is not None:
                    e_rot = e_rot + np.cross(T.rotation[:, 0], x_des)
                e = np.r_[cam_pos - T.translation, e_rot]
                if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-4:
                    break
                J = pin.computeFrameJacobian(self.model, self.data, self.full_q(q), self.cam,
                                             pin.LOCAL_WORLD_ALIGNED)[:, self.arm_idx]
                Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
                dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.2 * (READY - q))
                q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
            ok = np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 2e-3 and not self.hits_board(q)
            if ok and (best is None or np.linalg.norm(q - READY) < np.linalg.norm(best - READY)):
                best = q
        return best


def view_poses(quadrant, look_at=None):
    """Camera 0.50 m above the base plane, looking straight down at the quadrant's aim
    point; then fallback views over the 4 corners around it, for markers out of view."""
    sx, sy = QUADRANTS[quadrant]
    aim = np.array(look_at if look_at is not None else (0.35 * sx, 0.40 * sy), float)
    views = []
    for d in [(0, 0), (0.2, 0.15), (0.2, -0.15), (-0.2, 0.15), (-0.2, -0.15)]:
        t = np.r_[aim + d, BOARD_Z_GUESS]
        views.append((np.r_[t[:2], CAMERA_HEIGHT], t))
    return views


def ik_seeds(target):
    s = READY.copy()
    s[0] = np.arctan2(target[1], target[0])
    return [s, READY.copy()]


# ----------------------------------------------------------------------------- detection
def marker_object_points(size):
    h = size / 2   # marker frame: x right, y up, z out of the paper; order TL, TR, BR, BL
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)


def detect_markers(image, K, dist, size):
    """{id: centre (3,) in the camera frame} for markers 0..3 found in one image."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), params)
    corners, ids, _ = det.detectMarkers(gray)
    found = {}
    if ids is None:
        return found
    h, w = gray.shape
    for c, i in zip(corners, ids.ravel()):
        uv = c.reshape(4, 2)
        # a marker cut by the image edge can still be "detected", with the edge standing in
        # for its border -> wrong corners, wrong pose. Only trust markers fully in view.
        if np.any(uv < EDGE_MARGIN_PX) or np.any(uv[:, 0] > w - EDGE_MARGIN_PX) or np.any(uv[:, 1] > h - EDGE_MARGIN_PX):
            continue
        if i in MARKER_IDS:
            ok, rvec, tvec = cv2.solvePnP(marker_object_points(size), c.reshape(4, 2), K, dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                found[int(i)] = tvec.ravel()
    return found


def average_detections(frames):
    """Median over frames, per marker id -> {id: (centre_cam, n_frames)}."""
    out = {}
    for i in MARKER_IDS:
        pts = [f[i] for f in frames if i in f]
        if len(pts) >= max(1, len(frames) // 2):   # seen in under half the frames: unreliable
            out[i] = (np.median(pts, axis=0), len(pts))
    return out


# ----------------------------------------------------------------------------- plane fit
def fit_plane_ols(P):
    """OLS fit z = a x + b y + c. Returns (a, b, c), unit normal n (n_z > 0), d with n.p + d = 0,
    and the perpendicular residual of every point."""
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    (a, b, c), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    n = np.array([-a, -b, 1.0]) / np.linalg.norm([-a, -b, 1.0])
    d = -n[2] * c
    return (a, b, c), n, d, P @ n + d


def drawing_frame(P, n, d):
    """Origin at marker 0 (projected on the plane), x towards marker 1, z = plane normal."""
    proj = P - np.outer(P @ n + d, n)
    x = proj[1] - proj[0]
    x -= n * (x @ n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, y, n]
    T[:3, 3] = proj[0]
    return T, proj


def report(points_base, chain_log):
    P = np.array([points_base[i] for i in MARKER_IDS])
    (a, b, c), n, d, res = fit_plane_ols(P)
    T, proj = drawing_frame(P, n, d)
    local = (proj - T[:3, 3]) @ T[:3, :3]
    tilt = np.degrees(np.arccos(abs(n[2])))
    if local[3, 1] < 0:
        print('WARNING: marker 3 is on the -y side of the drawing frame -> marker IDs are not '
              'counter-clockwise 0,1,2,3 seen from above.')

    print('\n================ calibration done ================')
    print('Frame chain used (base -> hand -> camera -> marker):')
    for line in chain_log:
        print('  ' + line)
    print('\nMarker centres in the base frame [m]:')
    for i, p, r in zip(MARKER_IDS, P, res):
        print(f'  ID {i}:  x = {p[0]:+.4f}   y = {p[1]:+.4f}   z = {p[2]:+.4f}   (off plane {r*1e3:+.2f} mm)')
    print('\nDrawing plane (OLS fit z = a x + b y + c):')
    print(f'  z = {a:+.6f} x {b:+.6f} y {c:+.6f}')
    print(f'  {n[0]:+.6f} x {n[1]:+.6f} y {n[2]:+.6f} z {d:+.6f} = 0      (unit normal form)')
    print(f'  tilt from horizontal: {tilt:.3f} deg,  RMS residual: {np.sqrt(np.mean(res**2))*1e3:.2f} mm')
    print('\nDrawing frame in the base frame (origin = marker 0, x -> marker 1, z = normal):')
    for row in T:
        print('  [' + '  '.join(f'{v:+.5f}' for v in row) + ']')
    print('  marker centres in the drawing frame [m]: ' +
          ', '.join(f'ID {i} ({u:+.3f}, {v:+.3f})' for i, (u, v, _) in zip(MARKER_IDS, local)))
    return dict(points=P, abc=(a, b, c), normal=n, d=d, residuals=res, T_draw=T)


def save_yaml(result, path):
    import yaml
    a, b, c = result['abc']
    out = {
        'marker_centres_base': {int(i): [float(v) for v in p] for i, p in zip(MARKER_IDS, result['points'])},
        'plane_ols': {'a': float(a), 'b': float(b), 'c': float(c), 'equation': 'z = a*x + b*y + c'},
        'plane_normal_form': {'n': [float(v) for v in result['normal']], 'd': float(result['d'])},
        'residuals_mm': [float(r * 1e3) for r in result['residuals']],
        'T_base_drawing': [[float(v) for v in row] for row in result['T_draw']],
        'stamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(path, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(f'\nSaved {path}')


# ----------------------------------------------------------------------------- collection
def collect(robot, views, grab, move, frames_per_view, size):
    """Visit views until all 4 markers are seen. grab() -> (image, K, dist, arm_q); move(q)."""
    seen, log = {}, []
    for k, (cam_pos, target) in enumerate(views):
        if len(seen) == len(MARKER_IDS):
            break
        q = None
        for pull in (1.0, 0.85, 0.7, 0.55):   # out of reach straight above? lean in from closer
            cam_pos = np.r_[pull * target[:2], CAMERA_HEIGHT]
            q = robot.look_at_ik(cam_pos, target, ik_seeds(target), image_x=(1.0, 0.0, 0.0))
            if q is None:   # wrist can't turn the image along x here: let it roll freely
                q = robot.look_at_ik(cam_pos, target, ik_seeds(target))
            if q is not None:
                break
        if q is None:
            print(f'view {k}: no collision-free IK for camera at {cam_pos.round(2)}, skipping')
            continue
        print(f'view {k}: camera at {cam_pos.round(3)} looking at {target.round(3)}')
        move(q)
        frames, q_meas = [], None
        for _ in range(frames_per_view):
            img, K, dist, q_meas = grab()
            frames.append(detect_markers(img, K, dist, size))
        T_bh, T_bc = robot.fk(q_meas)               # FK of the *measured* joint angles
        T_hc = T_bh.actInv(T_bc)
        log.append(f'view {k}: base->hand  p = {np.round(T_bh.translation, 4)}')
        log.append(f'view {k}: hand->camera p = {np.round(T_hc.translation, 4)} (fixed, from the mount model)')
        for i, (p_cam, nf) in average_detections(frames).items():
            p_base = T_bc.act(p_cam)
            log.append(f'view {k}: camera->marker {i} p = {np.round(p_cam, 4)}  '
                       f'({nf}/{frames_per_view} frames) -> base {np.round(p_base, 4)}')
            if i not in seen or nf > seen[i][1]:      # keep the view that saw it most often
                seen[i] = (p_base, nf)
        print(f'   markers seen so far: {sorted(seen)}')
    missing = [i for i in MARKER_IDS if i not in seen]
    if missing:
        sys.exit(f'Calibration failed: markers {missing} never seen. Use --look-at to aim the camera.')
    return {i: v[0] for i, v in seen.items()}, log


# ----------------------------------------------------------------------------- real robot (ROS 2)
def run_ros(args, robot):
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from sensor_msgs.msg import Image, CameraInfo, JointState
    from control_msgs.action import FollowJointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from builtin_interfaces.msg import Duration
    from cv_bridge import CvBridge

    rclpy.init()
    node = Node('board_calibration')
    bridge, state = CvBridge(), {}
    node.create_subscription(JointState, '/joint_states', lambda m: state.__setitem__('js', m), 10)
    node.create_subscription(Image, args.image_topic, lambda m: state.__setitem__('img', m), 2)
    node.create_subscription(CameraInfo, args.info_topic, lambda m: state.__setitem__('info', m), 2)
    client = ActionClient(node, FollowJointTrajectory, args.controller + '/follow_joint_trajectory')

    def spin_until(cond, timeout, what):
        t0 = time.time()
        while not cond():
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.time() - t0 > timeout:
                sys.exit(f'Timed out waiting for {what}')

    def arm_q():
        js = state['js']
        pos = dict(zip(js.name, js.position))
        return np.array([pos[j] for j in ARM_JOINTS])

    spin_until(lambda: 'js' in state, 10, '/joint_states')

    def move(q):
        if args.no_move:
            input('   --no-move: put the arm in a pose that sees the board, then press Enter')
            return
        q0 = arm_q()
        T = max(2.0, np.max(np.abs(q - q0)) / MAX_JOINT_SPEED)
        if not args.yes and input(f'   move arm to {np.round(q, 3)} in {T:.1f} s? [y/N] ').lower() != 'y':
            sys.exit('aborted by user')
        if not client.wait_for_server(timeout_sec=10):
            sys.exit(f'No action server {args.controller}/follow_joint_trajectory')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint(positions=list(map(float, q)), velocities=[0.0] * 7,
                                  time_from_start=Duration(sec=int(T), nanosec=int((T % 1) * 1e9)))
        goal.trajectory.points = [pt]
        fut = client.send_goal_async(goal)
        spin_until(fut.done, 10, 'goal acceptance')
        if not fut.result().accepted:
            sys.exit('trajectory rejected by the controller')
        res = fut.result().get_result_async()
        spin_until(res.done, T + 15, 'the move to finish')
        settle = time.time() + 1.0                       # let the arm and the image settle
        spin_until(lambda: time.time() > settle, 5, 'settling')
        state['settled'] = node.get_clock().now().nanoseconds   # images older than this are stale
        err = np.max(np.abs(arm_q() - q))
        if err > 0.01:
            print(f'   WARNING: arm is {err:.3f} rad from the target (FK uses the measured angles anyway)')

    def grab():
        def fresh():   # an image taken after the arm stopped (stamp vs. our clock)
            if 'img' not in state or 'info' not in state:
                return False
            s = state['img'].header.stamp
            return s.sec * 1_000_000_000 + s.nanosec >= state.get('settled', 0)
        state.pop('img', None)
        spin_until(fresh, 5, f'a fresh image on {args.image_topic}')
        info = state['info']
        K = np.array(info.k).reshape(3, 3)
        dist = np.array(info.d) if len(info.d) else np.zeros(5)
        return bridge.imgmsg_to_cv2(state['img'], 'bgr8'), K, dist, arm_q()

    try:
        views = view_poses(args.quadrant, args.look_at)
        points, log = collect(robot, views, grab, move, args.frames, args.marker_size)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return points, log


# ----------------------------------------------------------------------------- self-test
def run_selftest(args, robot):
    """Synthetic board (tilted, 10 mm below base) rendered into a fake D435 image."""
    sys.path.insert(0, os.path.join(PROJECT, 'sim'))
    import aruco_render as ar
    rng = np.random.default_rng(0)
    a, b, c = 0.012, -0.020, BOARD_Z_GUESS        # true plane, ~1.3 deg tilt
    xy = [[0.15, -0.55], [0.60, -0.55], [0.60, -0.25], [0.15, -0.25]]
    truth, ex, ey = ar.board_layout(xy, (a, b, c))
    K, W, H = ar.d435_intrinsics()
    q_now = {'q': READY.copy()}

    def move(q):
        q_now['q'] = q

    def grab():
        _, T_bc = robot.fk(q_now['q'])
        img = ar.render(T_bc.rotation, T_bc.translation, K, W, H, truth, ex, ey, args.marker_size, rng)
        q_meas = q_now['q'] + rng.normal(0, 1e-4, 7)   # encoder noise
        if args.save_image:
            cv2.imwrite(args.save_image, img)
        return img, K, np.zeros(5), q_meas

    views = view_poses(args.quadrant, args.look_at if args.look_at else (0.375, -0.40))
    points, log = collect(robot, views, grab, move, args.frames, args.marker_size)
    print('\nself-test: error against the true marker centres [mm]: ' +
          ', '.join(f'ID {i} {np.linalg.norm(points[i] - truth[i])*1e3:.2f}' for i in MARKER_IDS))
    print(f'self-test: true plane z = {a:+.6f} x {b:+.6f} y {c:+.6f}')
    return points, log


# ----------------------------------------------------------------------------- printable markers
def print_markers(out_dir, size):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    A4 = (0.210, 0.297)
    for i in MARKER_IDS:
        fig = plt.figure(figsize=(A4[0] / 0.0254, A4[1] / 0.0254))
        x0, y0 = (A4[0] - size) / 2, (A4[1] - size) / 2
        ax = fig.add_axes([x0 / A4[0], y0 / A4[1], size / A4[0], size / A4[1]])
        ax.imshow(cv2.aruco.generateImageMarker(dictionary, i, 600), cmap='gray', interpolation='nearest')
        ax.axis('off')
        fig.text(0.5, 0.06, f'ArUco DICT_4X4_50  ID {i}   black square = {size*1e3:.0f} mm\n'
                 'Print at 100 % / actual size, then measure the black square and pass it as --marker-size',
                 ha='center', fontsize=9)
        path = os.path.join(out_dir, f'aruco_{i}.pdf')
        fig.savefig(path)
        plt.close(fig)
        print('wrote', path)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--marker-size', type=float, default=0.150, help='black square side [m], measure it!')
    ap.add_argument('--quadrant', choices=list(QUADRANTS), default='front-right')
    ap.add_argument('--look-at', type=float, nargs=2, metavar=('X', 'Y'), help='aim point on the board [m]')
    ap.add_argument('--frames', type=int, default=15, help='images averaged per view')
    ap.add_argument('--controller', default='/fr3_arm_controller')
    ap.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    ap.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    ap.add_argument('--no-move', action='store_true', help='you place the arm yourself (guiding mode)')
    ap.add_argument('--yes', action='store_true', help='do not ask before moving')
    ap.add_argument('--selftest', action='store_true', help='synthetic image, no robot or camera')
    ap.add_argument('--save-image', help='selftest: save the last synthetic image here')
    ap.add_argument('--print-markers', metavar='DIR', help='write 4 printable A4 marker PDFs and exit')
    ap.add_argument('--out', default=os.path.join(PROJECT, 'board_calibration.yaml'))
    args = ap.parse_args()

    if args.print_markers:
        print_markers(args.print_markers, args.marker_size)
        return
    robot = Robot()
    points, log = run_selftest(args, robot) if args.selftest else run_ros(args, robot)
    result = report(points, log)
    if not args.selftest:
        save_yaml(result, args.out)


if __name__ == '__main__':
    main()
