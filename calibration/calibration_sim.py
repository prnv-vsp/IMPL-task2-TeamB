#!/usr/bin/env python3
"""Calibrate the drawing board with 4 ArUco markers, in ONE shot from a pose you choose.

You find a "master view" once (free-drag the arm until the wrist D435 sees all 4 markers)
and give its 7 joint angles. The script then:
  1. reads where the arm is now, checks the straight joint-space move to the master view
     (joint limits, nothing touches the board) and moves there SLOWLY (--speed, rad/s)
     after you confirm,
  2. takes --frames images there, detects markers 0..3 (DICT_4X4_50) and gets each centre
     in the camera frame (solvePnP, median over frames). All 4 must be in view.
  3. chains base -> hand (FK of the measured joints) -> camera (mount model) -> marker,
  4. fits the board plane from the 4 centres: a plane through every 3 of them (4 planes),
     their unit normals combined by least squares (= normalised mean: the unit vector with
     the smallest sum of squared distances to all 4), and the offset d by least squares
     over all 4 points. Prints every triple plane as a check, builds the drawing frame and
     saves board_calibration.yaml.

Marker layout (IDs, seen from above):     3 ---- 2
                                          |      |      drawing x: 0 -> 1
                                          0 ---- 1      drawing y: 0 -> 3
Usage (simulation: ros2 launch sim/sim.launch.py running)
  python3 calibration_sim.py --save-pose master_pose.yaml          # store the arm's current pose
  python3 calibration_sim.py --pose-file master_pose.yaml          # move there slowly + calibrate
  python3 calibration_sim.py --joints 0.0 -0.2 0.0 -2.0 0.0 1.8 0.785
  python3 calibration_sim.py --selftest                            # no ROS: synthetic images
The real robot uses the same flow: calibration_real.py.
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

import numpy as np
import cv2
import pinocchio as pin

PROJECT = os.path.dirname(os.path.realpath(__file__))
XACRO = os.path.join(PROJECT, 'urdf', 'fr3_pen_camera.urdf.xacro')
BUILD = os.path.join(PROJECT, 'urdf', 'build_urdf.py')   # xacro + bare fingers when tools:=true

ARM_JOINTS = [f'fr3_joint{i}' for i in range(1, 8)]
READY = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
CAMERA_FRAME = 'camera_color_optical_frame'   # z = viewing direction (OpenCV convention)
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_IDS = (0, 1, 2, 3)
MARKER_SIZE = 0.050           # m, black square of the printed board markers (marker_sheet_A4.pdf)
JOINT_MARGIN = 0.05           # rad kept away from the joint limits
SPEED = 0.10                  # rad/s, fastest joint during the move to the master view
PATH_CHECKS = 60              # poses checked for board contact along the move
EDGE_MARGIN_PX = 15           # ignore markers with a corner this close to the image edge


# ----------------------------------------------------------------------------- model
class Robot:
    """FR3 + hand + camera mount + D435 + board (+ tools), loaded in Pinocchio."""

    def __init__(self, pen_case='none', camera_side=1, pen_length=None, xacro_args=()):
        extra = ([] if pen_length is None else [f'pen_length:={pen_length}']) + list(xacro_args)
        try:
            urdf = subprocess.run([sys.executable, BUILD, 'hand:=true', f'pen_case:={pen_case}',
                                   f'camera_side:={camera_side}', *extra],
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
        self.limits = (self.model.lowerPositionLimit[self.arm_idx], self.model.upperPositionLimit[self.arm_idx])
        self.lo, self.hi = self.limits[0] + JOINT_MARGIN, self.limits[1] - JOINT_MARGIN

    def full_q(self, arm, fingers=0.035):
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
        """True if any robot part touches the board (self-collision is not checked)."""
        import coal
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, self.full_q(arm))
        names = [g.name for g in self.geom.geometryObjects]
        b = [i for i, n in enumerate(names) if n.startswith('board_surface')][0]
        for i, n in enumerate(names):
            if i == b or n.startswith(('fr3_link0', 'pen_stand', 'duster')):   # fixed to the base, not robot parts
                continue
            res = coal.CollisionResult()
            coal.collide(self.geom.geometryObjects[i].geometry, self.gdata.oMg[i],
                         self.geom.geometryObjects[b].geometry, self.gdata.oMg[b],
                         coal.CollisionRequest(), res)
            if res.isCollision():
                return True
        return False

    def look_at_ik(self, cam_pos, target, image_x=(1.0, 0.0, 0.0)):
        """Arm angles that put the camera at cam_pos looking at target, image x along image_x.
        Only used to make a master view for the self-test."""
        z_des = (target - cam_pos) / np.linalg.norm(target - cam_pos)
        x_des = np.asarray(image_x, float) - z_des * (z_des @ image_x)
        x_des /= np.linalg.norm(x_des)
        seed = READY.copy()
        seed[0] = np.arctan2(target[1], target[0])
        q = seed
        for _ in range(600):
            pin.framesForwardKinematics(self.model, self.data, self.full_q(q))
            T = self.data.oMf[self.cam]
            e = np.r_[cam_pos - T.translation, np.cross(T.rotation[:, 2], z_des) + np.cross(T.rotation[:, 0], x_des)]
            if np.linalg.norm(e) < 1e-5:
                break
            J = pin.computeFrameJacobian(self.model, self.data, self.full_q(q), self.cam,
                                         pin.LOCAL_WORLD_ALIGNED)[:, self.arm_idx]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.2 * (READY - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q if np.linalg.norm(e) < 1e-3 else None


# ----------------------------------------------------------------------------- master view + move
def load_pose(args):
    """Master-view joint angles from --joints or --pose-file (YAML with 'joints: [7 numbers]')."""
    if args.joints is not None:
        return np.array(args.joints, float)
    if args.pose_file:
        import yaml
        with open(args.pose_file) as f:
            q = np.array(yaml.safe_load(f)['joints'], float)
        if q.shape != (7,):
            sys.exit(f'{args.pose_file}: "joints" must have 7 numbers')
        return q
    sys.exit('Give the master view: --pose-file master_pose.yaml (made with --save-pose) or --joints q1 ... q7')


def save_pose(q, path):
    import yaml
    with open(path, 'w') as f:
        yaml.safe_dump({'joints': [round(float(v), 5) for v in q], 'joint_names': ARM_JOINTS,
                        'stamp': time.strftime('%Y-%m-%d %H:%M:%S')}, f, sort_keys=False)
    print(f'Saved master view {np.round(q, 4).tolist()} to {path}')


def plan_move(robot, q0, q1, speed):
    """Checks the straight joint-space move q0 -> q1; returns its duration [s] or exits."""
    bad = [f'{j}: {v:+.3f} (limits {lo:+.3f}..{hi:+.3f})'
           for j, v, lo, hi in zip(ARM_JOINTS, q1, *robot.limits) if not lo + 0.01 < v < hi - 0.01]
    if bad:
        sys.exit('Master view is outside the joint limits:\n  ' + '\n  '.join(bad))
    for s in np.linspace(0, 1, PATH_CHECKS):
        if robot.hits_board(q0 + s * (q1 - q0)):
            sys.exit(f'The straight move would touch the board ({s*100:.0f} % of the way). '
                     'Move the arm closer to the master view by hand first.')
    return max(3.0, np.max(np.abs(q1 - q0)) / speed)


def confirm_move(q0, q1, T, robot, yes):
    _, T_bc = robot.fk(q1)
    print(f'Arm now:      {np.round(q0, 3).tolist()}')
    print(f'Master view:  {np.round(q1, 3).tolist()}')
    print(f'Largest joint change {np.max(np.abs(q1 - q0)):.3f} rad -> move takes {T:.1f} s. '
          f'Camera will be at {np.round(T_bc.translation, 3).tolist()} m.')
    if not yes and input('Move now? [y/N] ').strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')


def trajectory_goal(q, T):
    from control_msgs.action import FollowJointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from builtin_interfaces.msg import Duration
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = ARM_JOINTS
    goal.trajectory.points = [JointTrajectoryPoint(
        positions=list(map(float, q)), velocities=[0.0] * 7,
        time_from_start=Duration(sec=int(T), nanosec=int((T % 1) * 1e9)))]
    return goal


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


def markers_in_base(robot, frames, q_meas):
    """One shot: all 4 markers from one pose -> ({id: centre in base}, log lines) or exit."""
    T_bh, T_bc = robot.fk(q_meas)                  # FK of the *measured* joint angles
    avg = average_detections(frames)
    missing = [i for i in MARKER_IDS if i not in avg]
    if missing:
        sys.exit(f'Calibration failed: markers {missing} not (reliably) in view from the master view; '
                 f'seen {sorted(avg)}. Markers cut by the image edge are ignored. Pick a pose that '
                 'sees all 4 fully and save it again.')
    log = [f'joints (measured) = {np.round(q_meas, 4).tolist()}',
           f'base->hand   p = {np.round(T_bh.translation, 4)}',
           f'hand->camera p = {np.round(T_bh.actInv(T_bc).translation, 4)} (fixed, from the mount model)']
    points = {}
    for i, (p_cam, nf) in avg.items():
        points[i] = T_bc.act(p_cam)
        log.append(f'camera->marker {i} p = {np.round(p_cam, 4)} ({nf}/{len(frames)} frames) '
                   f'-> base {np.round(points[i], 4)}')
    return points, log


# ----------------------------------------------------------------------------- plane fit
def fit_plane_triples(P):
    """Plane from the 4 points via their 4 triples.
    Each triple (i, j, k) gives a plane with unit normal n_t = (pj-pi) x (pk-pi) / |..|, made
    to point up (+z). The combined normal is the least-squares unit vector
        n = argmin_|n|=1  sum_t |n - n_t|^2  = sum_t n_t / |sum_t n_t|
    and the offset d (n.p + d = 0) is the least-squares value over all 4 points, -mean(n.p).
    Returns n, d, perpendicular residual of every point, and the triple planes."""
    triples = []
    for t in itertools.combinations(range(len(P)), 3):
        a, b, c = P[list(t)]
        nt = np.cross(b - a, c - a)
        nt /= np.linalg.norm(nt)
        if nt[2] < 0:
            nt = -nt
        triples.append((t, nt, -nt @ a))
    s = np.sum([nt for _, nt, _ in triples], axis=0)
    n = s / np.linalg.norm(s)
    d = -np.mean(P @ n)
    return n, d, P @ n + d, triples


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
    n, d, res, triples = fit_plane_triples(P)
    a, b, c = -n[0] / n[2], -n[1] / n[2], -d / n[2]          # same plane as z = a x + b y + c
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
    print('\nPlanes through each 3 markers (check: they should agree to a fraction of a degree):')
    for t, nt, dt in triples:
        other = [i for i in range(4) if i not in t][0]
        ang = np.degrees(np.arccos(np.clip(nt @ n, -1, 1)))
        print(f'  markers {MARKER_IDS[t[0]]},{MARKER_IDS[t[1]]},{MARKER_IDS[t[2]]}: n = {np.round(nt, 6).tolist()}  '
              f'{ang:.3f} deg from the combined normal; marker {MARKER_IDS[other]} is '
              f'{(P[other] @ nt + dt)*1e3:+.2f} mm off this plane')
    print('\nDrawing plane (least-squares combination of the 4 triple-plane normals):')
    print(f'  {n[0]:+.6f} x {n[1]:+.6f} y {n[2]:+.6f} z {d:+.6f} = 0      (unit normal form)')
    print(f'  z = {a:+.6f} x {b:+.6f} y {c:+.6f}')
    print(f'  tilt from horizontal: {tilt:.3f} deg,  RMS residual: {np.sqrt(np.mean(res**2))*1e3:.2f} mm')
    print('\nDrawing frame in the base frame (origin = marker 0, x -> marker 1, z = normal):')
    for row in T:
        print('  [' + '  '.join(f'{v:+.5f}' for v in row) + ']')
    print('  marker centres in the drawing frame [m]: ' +
          ', '.join(f'ID {i} ({u:+.3f}, {v:+.3f})' for i, (u, v, _) in zip(MARKER_IDS, local)))

    edges = board_edges(proj)
    print('\n================ BOARD (base frame, metres) ================')
    print('4 corner points (marker centres projected onto the fitted plane):')
    for i, p in zip(MARKER_IDS, proj):
        print(f'  P{i} = [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}]')
    print('4 edges (going round 0 -> 1 -> 2 -> 3 -> 0):')
    for e in edges:
        v, u = e['vector'], e['direction']
        print(f'  P{e["from"]} -> P{e["to"]}:  length {e["length"]:.4f}   '
              f'vector [{v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f}]   direction [{u[0]:+.4f}, {u[1]:+.4f}, {u[2]:+.4f}]')
    print(f'Normal (unit, pointing up out of the board): [{n[0]:+.6f}, {n[1]:+.6f}, {n[2]:+.6f}]')
    return dict(points=P, abc=(a, b, c), normal=n, d=d, residuals=res, T_draw=T, triples=triples,
                corners=proj, edges=edges)


def board_edges(corners):
    """Edges P0->P1->P2->P3->P0: vector, length and unit direction of each."""
    edges = []
    for k in range(len(corners)):
        a, b = corners[k], corners[(k + 1) % len(corners)]
        v = b - a
        edges.append({'from': MARKER_IDS[k], 'to': MARKER_IDS[(k + 1) % len(corners)], 'vector': v,
                      'length': float(np.linalg.norm(v)), 'direction': v / np.linalg.norm(v)})
    return edges


def save_yaml(result, path, master_q=None):
    import yaml
    a, b, c = result['abc']
    out = {
        'board': {
            'frame': 'robot base, metres',
            'corners': {int(i): [float(v) for v in p] for i, p in zip(MARKER_IDS, result['corners'])},
            'edges': [{'from': int(e['from']), 'to': int(e['to']), 'length': e['length'],
                       'vector': [float(v) for v in e['vector']],
                       'direction': [float(v) for v in e['direction']]} for e in result['edges']],
            'normal': [float(v) for v in result['normal']],
            'note': 'corners = marker centres projected onto the fitted plane; normal points up, out of the board',
        },
        'marker_centres_base':{int(i): [float(v) for v in p] for i, p in zip(MARKER_IDS, result['points'])},
        'plane_normal_form': {'n': [float(v) for v in result['normal']], 'd': float(result['d']),
                              'equation': 'n . p + d = 0',
                              'method': 'least-squares combination of the 4 triple-plane normals'},
        'plane': {'a': float(a), 'b': float(b), 'c': float(c), 'equation': 'z = a*x + b*y + c'},
        'triple_planes': [{'markers': [MARKER_IDS[i] for i in t], 'n': [float(v) for v in nt], 'd': float(dt)}
                          for t, nt, dt in result['triples']],
        'residuals_mm': [float(r * 1e3) for r in result['residuals']],
        'T_base_drawing': [[float(v) for v in row] for row in result['T_draw']],
        'stamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    if master_q is not None:
        out['master_view_joints'] = [float(v) for v in master_q]
    with open(path, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(f'\nSaved {path}')


# ----------------------------------------------------------------------------- simulation (ROS 2)
def run_ros(args, robot):
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from sensor_msgs.msg import Image, CameraInfo, JointState
    from control_msgs.action import FollowJointTrajectory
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
        pos = dict(zip(state['js'].name, state['js'].position))
        return np.array([pos[j] for j in ARM_JOINTS])

    try:
        spin_until(lambda: 'js' in state, 10, '/joint_states (is sim/sim.launch.py running?)')
        if args.save_pose:
            save_pose(arm_q(), args.save_pose)
            return None
        q1, q0 = load_pose(args), arm_q()
        T = plan_move(robot, q0, q1, args.speed)
        confirm_move(q0, q1, T, robot, args.yes)
        if not client.wait_for_server(timeout_sec=10):
            sys.exit(f'No action server {args.controller}/follow_joint_trajectory')
        fut = client.send_goal_async(trajectory_goal(q1, T))
        spin_until(fut.done, 10, 'goal acceptance')
        if not fut.result().accepted:
            sys.exit('trajectory rejected by the controller')
        res = fut.result().get_result_async()
        spin_until(res.done, T + 15, 'the move to finish')
        settle = time.time() + 1.0                                  # let the arm and the image settle
        spin_until(lambda: time.time() > settle, 5, 'settling')
        settled = node.get_clock().now().nanoseconds                # images older than this are stale
        err = np.max(np.abs(arm_q() - q1))
        if err > 0.01:
            print(f'WARNING: arm is {err:.3f} rad from the master view (FK uses the measured angles anyway)')

        frames, qs = [], []
        for _ in range(args.frames):
            state.pop('img', None)
            spin_until(lambda: 'img' in state and 'info' in state and
                       state['img'].header.stamp.sec * 1_000_000_000 + state['img'].header.stamp.nanosec >= settled,
                       5, f'a fresh image on {args.image_topic}')
            K = np.array(state['info'].k).reshape(3, 3)
            dist = np.array(state['info'].d) if len(state['info'].d) else np.zeros(5)
            frames.append(detect_markers(bridge.imgmsg_to_cv2(state['img'], 'bgr8'), K, dist, args.marker_size))
            qs.append(arm_q())
        points, log = markers_in_base(robot, frames, np.mean(qs, axis=0))
        return points, log, q1
    finally:
        node.destroy_node()
        rclpy.shutdown()


# ----------------------------------------------------------------------------- self-test
def run_selftest(args, robot):
    """Synthetic board (tilted ~1.3 deg, 10 mm below base) rendered into a fake D435 image,
    seen from one master view (given, or straight above the markers' centre)."""
    sys.path.insert(0, os.path.join(PROJECT, 'sim'))
    import aruco_render as ar
    rng = np.random.default_rng(0)
    a, b, c = 0.012, -0.020, -0.010                 # true plane z = a x + b y + c
    xy = [[0.15, -0.55], [0.60, -0.55], [0.60, -0.25], [0.15, -0.25]]
    truth, ex, ey = ar.board_layout(xy, (a, b, c))
    K, W, H = ar.d435_intrinsics()
    if args.joints is not None or args.pose_file:
        q = load_pose(args)
    else:
        q = robot.look_at_ik(np.array([0.375, -0.40, 0.55]), np.array([0.375, -0.40, c]))
        print(f'self-test master view (camera 0.55 m above the markers): {np.round(q, 4).tolist()}')
    _, T_bc = robot.fk(q)
    frames = []
    for _ in range(args.frames):
        img = ar.render(T_bc.rotation, T_bc.translation, K, W, H, truth, ex, ey, args.marker_size, rng)
        frames.append(detect_markers(img, K, np.zeros(5), args.marker_size))
    if args.save_image:
        cv2.imwrite(args.save_image, img)
    points, log = markers_in_base(robot, frames, q + rng.normal(0, 1e-4, 7))   # encoder noise
    n_true = np.array([-a, -b, 1.0]) / np.linalg.norm([-a, -b, 1.0])
    return points, log, q, truth, n_true, (a, b, c)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--joints', type=float, nargs=7, metavar='Q', help='master view joint angles [rad]')
    ap.add_argument('--pose-file', help='master view from a YAML file (made with --save-pose)')
    ap.add_argument('--save-pose', metavar='FILE', help="save the arm's current joint angles as the master view and exit")
    ap.add_argument('--marker-size', type=float, default=MARKER_SIZE, help='black square side [m], measure it!')
    ap.add_argument('--speed', type=float, default=SPEED, help='fastest joint speed for the move [rad/s]')
    ap.add_argument('--frames', type=int, default=15, help='images averaged at the master view')
    ap.add_argument('--controller', default='/fr3_arm_controller')
    ap.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    ap.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    ap.add_argument('--yes', action='store_true', help='do not ask before moving')
    ap.add_argument('--selftest', action='store_true', help='synthetic images, no ROS')
    ap.add_argument('--save-image', help='selftest: save the last synthetic image here')
    ap.add_argument('--out', default=os.path.join(PROJECT, 'board_calibration.yaml'))
    args = ap.parse_args()
    if not 0.005 < args.speed <= 0.5:
        sys.exit('--speed is in rad/s, between 0.005 and 0.5')

    robot = Robot()
    if args.selftest:
        points, log, q, truth, n_true, abc = run_selftest(args, robot)
        result = report(points, log)
        ang = np.degrees(np.arccos(np.clip(result['normal'] @ n_true, -1, 1)))
        print('\nself-test against the truth:')
        print('  marker error [mm]: ' + ', '.join(
            f'ID {i} {np.linalg.norm(points[i] - truth[i])*1e3:.2f}' for i in MARKER_IDS))
        print(f'  normal error: {ang:.3f} deg   (true plane z = {abc[0]:+.6f} x {abc[1]:+.6f} y {abc[2]:+.6f})')
        return
    out = run_ros(args, robot)
    if out is None:
        return
    points, log, q = out
    save_yaml(report(points, log), args.out, q)


if __name__ == '__main__':
    main()
