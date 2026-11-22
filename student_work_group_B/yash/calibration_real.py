#!/usr/bin/env python3
"""Board calibration on the REAL Franka FR3 + Intel RealSense D435, in ONE shot from your master view.

Step 1 - record the master view (arm weightless, you drag it):
  You drag the arm until the live overlay shows all 4 markers green (4/4), hold it still and
  press Enter. The joint angles are saved to a pose file. Nothing moves.
Step 2 - calibrate (arm under Franka's joint trajectory controller):
  The script reads where the arm is, checks the straight joint-space move to the master view
  (joint limits, nothing touches the board), shows it and asks, then moves there SLOWLY
  (--speed, default 0.1 rad/s). There it records 30 frames + joint angles with the arm still,
  needs all 4 markers in that one view, chains base -> hand (FK) -> camera (mount model) ->
  marker and fits the plane from the 4 triple planes (same maths as calibration_sim.py).

Extra checks (skipped if the topic is missing):
  * D435 depth: marker distance from the depth image vs. from the ArUco pose -> catches a
    wrong --marker-size or a badly printed marker (needs align_depth.enable:=true)
  * Franka's own end-effector pose (franka_robot_state_broadcaster/current_pose) vs. our FK

---------------------------------------------------------------- how to run
  every terminal:  source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
  camera (keep it running):
       ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true rgb_camera.color_profile:=1280,720,30
  live view with marker overlay:
       ros2 run rqt_image_view rqt_image_view /calibration/overlay

  Step 1  (Desk: brakes open, FCI on)
       ros2 launch franka_bringup example.launch.py controller_name:=gravity_compensation_example_controller
       python3 calibration_real.py --save-pose master_pose.yaml            # Franka namespace NS_1
     then stop the Franka launch (Ctrl-C).
  Step 2
       ros2 launch franka_fr3_moveit_config moveit.launch.py robot_ip:=<FR3 IP>
       python3 calibration_real.py --pose-file master_pose.yaml --marker-size 0.050

Keep a hand on the external stop button, in both steps.
"""
import argparse
import os
import sys
import threading
import time

import numpy as np
import cv2

import calibration_sim as cal

FRAMES = 30                 # frames averaged per capture
STILL_RAD = 0.002           # max joint motion during a capture
DEPTH_TOPIC = '/camera/camera/aligned_depth_to_color/image_raw'


class RealCalibration:
    def __init__(self, args):
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from sensor_msgs.msg import Image, CameraInfo, JointState
        from geometry_msgs.msg import PoseStamped
        from cv_bridge import CvBridge

        self.args, self.bridge, self.lock = args, CvBridge(), threading.Lock()
        self.js = self.info = self.depth = self.franka_pose = None
        self.capture = None                     # list of (image, q) while capturing
        self.capture_after = 0                  # ns; images stamped earlier are ignored
        ns = '/' + args.ns.strip('/') if args.ns.strip('/') else ''
        self.ns = ns

        rclpy.init()
        self.node = Node('board_calibration_real')
        fast, heavy = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        self.node.create_subscription(JointState, f'{ns}/joint_states', self.on_js, 10, callback_group=fast)
        self.node.create_subscription(CameraInfo, args.info_topic, self.on_info, 2, callback_group=fast)
        self.node.create_subscription(PoseStamped, f'{ns}/franka_robot_state_broadcaster/current_pose',
                                      self.on_franka_pose, 2, callback_group=fast)
        self.node.create_subscription(Image, args.image_topic, self.on_image, 2, callback_group=heavy)
        self.node.create_subscription(Image, DEPTH_TOPIC, self.on_depth, 2, callback_group=fast)
        self.pub_overlay = self.node.create_publisher(Image, '/calibration/overlay', 2)
        self.joint_topic = f'{ns}/joint_states'
        from rclpy.action import ActionClient
        from control_msgs.action import FollowJointTrajectory
        self.action = f'{ns}{args.controller}/follow_joint_trajectory'
        self.client = ActionClient(self.node, FollowJointTrajectory, self.action, callback_group=fast)

        self.executor = MultiThreadedExecutor(num_threads=3)
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cal.ARUCO_DICT), params)

    # ------------------------------------------------------------------ callbacks
    def on_js(self, m):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in cal.ARM_JOINTS):
            with self.lock:
                self.js = np.array([pos[j] for j in cal.ARM_JOINTS])

    def on_info(self, m):
        with self.lock:
            self.info = (np.array(m.k).reshape(3, 3), np.array(m.d) if len(m.d) else np.zeros(5))

    def on_depth(self, m):
        with self.lock:
            self.depth = m

    def on_franka_pose(self, m):
        with self.lock:
            self.franka_pose = m

    def on_image(self, m):
        img = self.bridge.imgmsg_to_cv2(m, 'bgr8')
        with self.lock:
            if self.capture is not None and len(self.capture) < FRAMES and self.js is not None and \
                    m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec >= self.capture_after:
                self.capture.append((img, self.js.copy(), m))
        self.publish_overlay(img.copy(), m.header)   # the overlay draws on its image: never on a captured one

    def publish_overlay(self, img, header):
        """Live view: green = usable marker, orange = cut by the image edge (ignored)."""
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        h, w = img.shape[:2]
        m = cal.EDGE_MARGIN_PX
        good = []
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                uv = c.reshape(4, 2)
                inside = not (np.any(uv < m) or np.any(uv[:, 0] > w - m) or np.any(uv[:, 1] > h - m))
                ok = inside and i in cal.MARKER_IDS
                color = (60, 200, 60) if ok else (0, 150, 255)
                cv2.polylines(img, [uv.astype(np.int32)], True, color, 3)
                cv2.putText(img, f'ID {i}', tuple(uv[0].astype(int) + [0, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                if ok:
                    good.append(int(i))
        n = len(set(good))
        text = f'{n}/4 markers usable {sorted(set(good))}' + ('  -> hold still, press Enter' if n == 4 else '')
        cv2.rectangle(img, (0, 0), (w, 44), (30, 30, 30), -1)
        cv2.putText(img, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 200, 60) if n == 4 else (230, 230, 230), 2)
        out = self.bridge.cv2_to_imgmsg(img, 'bgr8')
        out.header = header
        self.pub_overlay.publish(out)

    # ------------------------------------------------------------------ steps
    def wait_for_inputs(self):
        t0 = time.time()
        while True:
            with self.lock:
                missing = [n for n, v in [(self.joint_topic, self.js), (self.args.info_topic, self.info)] if v is None]
            if not missing:
                return
            if time.time() - t0 > 15:
                sys.exit(f'No data on {missing}. Are the Franka launch (namespace --ns {self.args.ns!r}) and the '
                         'RealSense driver running?')
            time.sleep(0.1)

    def grab(self):
        """Record FRAMES frames + joint angles; returns (detections per frame, q_mean) or None."""
        time.sleep(0.3)                                   # drop frames from the key press / the move
        with self.lock:
            self.capture_after = self.node.get_clock().now().nanoseconds
            self.capture = []
        t0 = time.time()
        while True:
            with self.lock:
                n = len(self.capture)
            if n >= FRAMES:
                break
            if time.time() - t0 > 10:
                print('   camera images stopped arriving, capture aborted')
                with self.lock:
                    self.capture = None
                return None
            time.sleep(0.02)
        with self.lock:
            frames, self.capture = self.capture, None
            K, dist = self.info
            depth = self.depth
        qs = np.array([q for _, q, _ in frames])
        moved = np.max(qs.max(0) - qs.min(0))
        if moved > STILL_RAD:
            print(f'   the arm moved {moved:.4f} rad during the capture: hold it still and press Enter again')
            return None
        dets = [cal.detect_markers(img, K, dist, self.args.marker_size) for img, _, _ in frames]
        return dets, qs.mean(0), K, depth

    def depth_check(self, depth_msg, K, centres_cam):
        """Distance to each marker from the D435 depth image vs. from the ArUco pose."""
        if depth_msg is None:
            return []
        d = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough').astype(float)
        scale = 0.001 if depth_msg.encoding == '16UC1' else 1.0      # driver publishes mm
        lines = []
        for i, p in centres_cam.items():
            u, v = (K @ (p / p[2]))[:2].astype(int)
            patch = d[max(0, v - 4):v + 5, max(0, u - 4):u + 5] * scale
            patch = patch[patch > 0]
            if len(patch) < 10:
                continue
            z_depth = np.median(patch)
            lines.append(f'marker {i}: distance from ArUco {p[2]:.4f} m, from depth {z_depth:.4f} m '
                         f'(diff {(p[2] - z_depth) * 1e3:+.1f} mm)')
        return lines

    def fk_check(self, robot, q):
        """Our model's hand TCP vs. Franka's own O_T_EE (needs the Franka Hand set as EE in Desk)."""
        with self.lock:
            fp = self.franka_pose
        if fp is None:
            return None
        import pinocchio as pin
        pin.framesForwardKinematics(robot.model, robot.data, robot.full_q(q))
        ours = robot.data.oMf[robot.model.getFrameId('fr3_hand_tcp')]
        p = fp.pose.position
        o = fp.pose.orientation
        theirs = pin.SE3(pin.Quaternion(o.w, o.x, o.y, o.z).matrix(), np.array([p.x, p.y, p.z]))
        dp = np.linalg.norm(ours.translation - theirs.translation) * 1e3
        dang = np.degrees(np.linalg.norm(pin.log3(ours.rotation.T @ theirs.rotation)))
        return dp, dang

    def arm_q(self):
        with self.lock:
            return None if self.js is None else self.js.copy()

    def save_master_view(self):
        print('Drag the arm until the overlay shows 4/4 markers (green), let go, hold it still,')
        print('then press Enter here. Type q + Enter to stop.\n')
        while True:
            try:
                answer = input('[Enter] save this pose   [q] quit > ').strip().lower()
            except EOFError:
                answer = 'q'
            if answer == 'q':
                print('stopped, nothing saved')
                return
            qs = []
            t_end = time.time() + 1.0
            while time.time() < t_end:                    # 1 s of joint angles: is the arm still?
                qs.append(self.arm_q())
                time.sleep(0.02)
            qs = np.array(qs)
            if np.max(qs.max(0) - qs.min(0)) > STILL_RAD:
                print('   the arm moved while saving: hold it still and press Enter again')
                continue
            cal.save_pose(qs.mean(0), self.args.save_pose)
            print('Now stop the Franka launch and start moveit.launch.py for step 2 (see --help).')
            return

    def move_to(self, robot, q1):
        q0 = self.arm_q()
        T = cal.plan_move(robot, q0, q1, self.args.speed)
        cal.confirm_move(q0, q1, T, robot, yes=False)       # always ask on the real robot
        if not self.client.wait_for_server(timeout_sec=10):
            sys.exit(f'No action server {self.action}. Is moveit.launch.py running (and --ns right)?')
        fut = self.client.send_goal_async(cal.trajectory_goal(q1, T))
        self.wait(fut.done, 10, 'goal acceptance')
        if not fut.result().accepted:
            sys.exit('trajectory rejected by the controller')
        res = fut.result().get_result_async()
        self.wait(res.done, T + 20, 'the move to finish')
        if res.result().result.error_code != 0:
            sys.exit(f'move failed: error {res.result().result.error_code} {res.result().result.error_string}')
        time.sleep(1.0)                                   # let the arm and the image settle
        err = np.max(np.abs(self.arm_q() - q1))
        print(f'At the master view (largest joint error {err:.4f} rad).')

    @staticmethod
    def wait(cond, timeout, what):
        t0 = time.time()
        while not cond():
            if time.time() - t0 > timeout:
                sys.exit(f'Timed out waiting for {what}')
            time.sleep(0.02)

    def run(self):
        self.wait_for_inputs()
        if self.args.save_pose:
            return self.save_master_view()
        robot = cal.Robot(camera_side=self.args.camera_side)
        q1 = cal.load_pose(self.args)
        self.move_to(robot, q1)
        for attempt in range(3):
            res = self.grab()
            if res is not None:
                break
        else:
            sys.exit('could not get a still capture at the master view')
        dets, q, K, depth = res
        points, log = cal.markers_in_base(robot, dets, q)
        checks = self.depth_check(depth, K, {i: cal.average_detections(dets)[i][0] for i in cal.MARKER_IDS})
        fk = self.fk_check(robot, q)
        if fk is not None:
            checks.append(f'our FK vs Franka O_T_EE: {fk[0]:.2f} mm, {fk[1]:.3f} deg')
        result = cal.report(points, log)
        print('\nHardware checks:')
        for c in checks or ['(no depth image and no Franka pose topic: checks skipped)']:
            print('  ' + c)
        print('  note: hand->camera comes from the CAD mount model; a hand-eye calibration removes that error.')
        cal.save_yaml(result, self.args.out, q1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--save-pose', metavar='FILE', help='step 1: save the dragged pose as the master view')
    ap.add_argument('--pose-file', help='step 2: master view YAML (from --save-pose)')
    ap.add_argument('--joints', type=float, nargs=7, metavar='Q', help='step 2: master view joint angles [rad]')
    ap.add_argument('--marker-size', type=float, help='step 2: black square side in metres, measured on the printout')
    ap.add_argument('--speed', type=float, default=cal.SPEED, help='fastest joint speed for the move [rad/s]')
    ap.add_argument('--ns', help="Franka namespace. Default: NS_1 for --save-pose (franka_bringup), "
                                 "'' for step 2 (moveit.launch.py)")
    ap.add_argument('--controller', default='/fr3_arm_controller')
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1, help='hand screw hole the mount is on')
    ap.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    ap.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    ap.add_argument('--out', default=os.path.join(cal.PROJECT, 'board_calibration.yaml'))
    args = ap.parse_args()
    if args.ns is None:
        args.ns = 'NS_1' if args.save_pose else ''
    if not args.save_pose:
        if args.marker_size is None:
            sys.exit('--marker-size is required (the black square you measured, e.g. 0.050)')
        if not 0.02 < args.marker_size < 0.30:
            sys.exit('--marker-size is in metres (e.g. 0.050 for 50 mm)')
        if args.joints is None and not args.pose_file:
            sys.exit('give the master view: --pose-file master_pose.yaml (step 1 makes it) or --joints q1 ... q7')
        if not 0.005 < args.speed <= 0.3:
            sys.exit('--speed is in rad/s, between 0.005 and 0.3 on the real robot')
    calib = RealCalibration(args)
    try:
        calib.run()
    finally:                      # stop the ROS thread cleanly on every exit path
        import rclpy
        rclpy.try_shutdown()
        calib.executor.shutdown(timeout_sec=1.0)


if __name__ == '__main__':
    main()
