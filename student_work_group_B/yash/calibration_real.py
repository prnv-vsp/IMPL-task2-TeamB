#!/usr/bin/env python3
"""Board calibration on the REAL Franka FR3 + Intel RealSense D435. The script never moves the arm.

You drag the arm by hand (gravity compensation) until the wrist camera sees all 4 ArUco
markers, watch the live overlay to check it, and press Enter. The script then:
  1. records 30 camera frames + the joint angles while the arm is held still,
  2. detects markers 0..3 (OpenCV ArUco, DICT_4X4_50) and gets each centre in the camera frame,
  3. chains base -> hand (FK of the measured joints) -> camera (bracket model) -> marker,
  4. fits the board plane z = a x + b y + c by OLS and prints / saves the result
     (same maths as calibration_sim.py, which it imports).
If one pose cannot see all 4 markers, capture several poses: markers add up until all 4 are found.

Extra checks on real hardware (skipped if the topic is missing):
  * D435 depth: marker distance from the depth image vs. from the ArUco pose -> catches a
    wrong --marker-size or a badly printed marker (needs align_depth.enable:=true)
  * Franka's own end-effector pose (franka_robot_state_broadcaster/current_pose) vs. our FK
    -> catches a wrong robot model / base frame

---------------------------------------------------------------- how to run (4 terminals)
  every terminal:  source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash

  1  Franka, arm weightless so it can be dragged (Desk: brakes open, FCI on, robot blue):
       ros2 launch franka_bringup example.launch.py controller_name:=gravity_compensation_example_controller
     (robot IP / namespace are in franka_bringup/config/franka.config.yaml, default namespace NS_1)
  2  Camera driver:
       ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true rgb_camera.color_profile:=1280,720,30
  3  This script:
       python3 calibration_real.py --marker-size 0.150        # the black square you MEASURED, in m
  4  Live view with marker overlay:
       ros2 run rqt_image_view rqt_image_view /calibration/overlay

Keep a hand on the external stop button. In gravity compensation the arm floats: it does not
hold a pose by itself if something pushes it.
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
        ns = '/' + args.ns.strip('/') if args.ns.strip('/') else ''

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
            if self.capture is not None and len(self.capture) < FRAMES and self.js is not None:
                self.capture.append((img, self.js.copy(), m))
        self.publish_overlay(img, m.header)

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
        text = f'{n}/4 markers usable {sorted(set(good))}' + ('  -> press Enter to capture' if n == 4 else '')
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
        time.sleep(0.3)                                   # drop frames from the key press
        with self.lock:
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

    def run(self):
        robot = cal.Robot(camera_side=self.args.camera_side)
        self.wait_for_inputs()
        print(__doc__.split('------')[0].strip().splitlines()[0])
        print('\nDrag the arm until the overlay shows 4/4 markers (green), let go, hold it still,')
        print('then press Enter here. Type q + Enter to stop.\n')
        seen, log, checks = {}, [], []
        k = 0
        while len(seen) < len(cal.MARKER_IDS):
            try:
                answer = input(f'capture {k}: [Enter] capture   [q] quit > ').strip().lower()
            except EOFError:          # Ctrl+D or end of piped input
                answer = 'q'
            if answer == 'q':
                print('stopped by user, nothing saved')
                return
            res = self.grab()
            if res is None:
                continue
            dets, q, K, depth = res
            T_bh, T_bc = robot.fk(q)
            T_hc = T_bh.actInv(T_bc)
            avg = cal.average_detections(dets)
            if not avg:
                print('   no usable marker in view (cut-off markers are ignored)')
                continue
            log.append(f'capture {k}: joints = {np.round(q, 4).tolist()}')
            log.append(f'capture {k}: base->hand  p = {np.round(T_bh.translation, 4)}')
            log.append(f'capture {k}: hand->camera p = {np.round(T_hc.translation, 4)} (fixed, from the mount model)')
            for i, (p_cam, nf) in avg.items():
                p_base = T_bc.act(p_cam)
                log.append(f'capture {k}: camera->marker {i} p = {np.round(p_cam, 4)} ({nf}/{FRAMES} frames) '
                           f'-> base {np.round(p_base, 4)}')
                if i not in seen or nf > seen[i][1]:
                    seen[i] = (p_base, nf)
            checks += [f'capture {k}: ' + s for s in self.depth_check(depth, K, {i: v[0] for i, v in avg.items()})]
            fk = self.fk_check(robot, q)
            if fk is not None:
                checks.append(f'capture {k}: our FK vs Franka O_T_EE: {fk[0]:.2f} mm, {fk[1]:.3f} deg')
            missing = [i for i in cal.MARKER_IDS if i not in seen]
            print(f'   got markers {sorted(avg)}; collected so far {sorted(seen)}'
                  + (f'; still missing {missing}: move to a pose that sees them' if missing else ''))
            k += 1

        result = cal.report({i: v[0] for i, v in seen.items()}, log)
        print('\nHardware checks:')
        for c in checks or ['  (no depth image and no Franka pose topic: checks skipped)']:
            print('  ' + c)
        print('  note: hand->camera comes from the CAD bracket model; a hand-eye calibration removes that error.')
        cal.save_yaml(result, self.args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--marker-size', type=float, required=True,
                    help='side of the black square in metres, measured on the printout')
    ap.add_argument('--ns', default='NS_1', help="Franka namespace (franka.config.yaml); '' for moveit.launch.py")
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1, help='hand screw hole the mount is on')
    ap.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    ap.add_argument('--info-topic', default='/camera/camera/color/camera_info')
    ap.add_argument('--out', default=os.path.join(cal.PROJECT, 'board_calibration.yaml'))
    args = ap.parse_args()
    if not 0.02 < args.marker_size < 0.30:
        sys.exit('--marker-size is in metres (e.g. 0.150 for 150 mm)')
    calib = RealCalibration(args)
    try:
        calib.run()
    finally:                      # stop the ROS thread cleanly on every exit path
        import rclpy
        rclpy.try_shutdown()
        calib.executor.shutdown(timeout_sec=1.0)


if __name__ == '__main__':
    main()
