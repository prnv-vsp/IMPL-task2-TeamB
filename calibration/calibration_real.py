#!/usr/bin/env python3
"""Board calibration on the REAL Franka FR3 + Intel RealSense D435. The robot is NOT moved.

You put the arm where the wrist D435 sees all 4 board markers (Desk jogging or hand guiding).
This script shows the live camera feed with the markers outlined (green = usable). Click in
the window (or press Space / Enter) and it
  1. records --frames images and, for each, the joint angles (pylibfranka, read only),
  2. checks the arm stayed still, finds markers 0..3 in the images (all 4 must be in view),
  3. chains base -> hand (FK of the measured joints) -> camera (mount model) -> marker,
  4. fits the board plane (same maths as calibration_sim.py) and prints + saves
       - the 4 corner points, the 4 edges and the plane normal (base frame, metres),
       - the plane equation and the drawing frame T_base_drawing,
     to board_calibration.yaml.
Click again to redo it (the file is overwritten). q / Esc quits.

Extra checks printed after each calibration:
  * D435 depth: marker distance from the depth image vs. from the ArUco pose -> catches a
    wrong --marker-size or a badly printed marker
  * Franka's own end-effector pose (O_T_EE) vs. our FK (needs the Franka Hand set as end
    effector in Desk)

---------------------------------------------------------------- how to run
  Desk: brakes open, FCI activated. Nothing else may be connected to the robot over FCI
  (no franka_ros2 launch running). Close other programs that use the camera.
  The robot model is built with xacro, so source ROS + the Franka workspace once:
       source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
       source ~/IMPL_Assignemnt2_FR3/bin/activate
       python3 calibration_real.py --ip 172.16.0.2 --marker-size 0.050
  Without a robot connection (joint angles typed in, in radians, e.g. read from Desk):
       python3 calibration_real.py --joints -0.7854 0 0 -0.9599 0 1.0472 1.5708 --marker-size 0.050
"""
import argparse
import os
import sys
import time

import numpy as np
import cv2

import calibration_sim as cal

FRAMES = 30                 # frames averaged per capture
STILL_RAD = 0.002           # max joint motion during a capture
WIDTH, HEIGHT, FPS = 1280, 720, 30
WINDOW = 'Board calibration: click / Space = calibrate, q = quit'
GREEN, ORANGE, GREY = (60, 200, 60), (0, 150, 255), (230, 230, 230)


# ----------------------------------------------------------------------------- robot (read only)
class Arm:
    """Joint angles + Franka's EE pose from pylibfranka, or fixed angles from --joints."""

    def __init__(self, args):
        self.fixed = None if args.joints is None else np.array(args.joints, float)
        self.robot = None
        if self.fixed is not None:
            return
        import pylibfranka
        rt = pylibfranka.RealtimeConfig.kEnforce if 'PREEMPT_RT' in os.uname().version \
            else pylibfranka.RealtimeConfig.kIgnore   # read_once only: no real-time loop needed
        print(f'Connecting to the robot at {args.ip} ...')
        try:
            self.robot = pylibfranka.Robot(args.ip, rt)
        except Exception as e:
            sys.exit(f'Could not connect to {args.ip}: {e}\n'
                     'Is FCI activated in Desk, the network set up and no other FCI program running?')
        print('Connected (read only, the robot will not move).')

    def read(self):
        """(q (7,), O_T_EE 4x4 or None)"""
        if self.robot is None:
            return self.fixed.copy(), None
        s = self.robot.read_once()
        return np.array(s.q), np.array(s.O_T_EE).reshape(4, 4, order='F')   # libfranka: column-major


# ----------------------------------------------------------------------------- camera
class Camera:
    def __init__(self):
        import pyrealsense2 as rs
        if not rs.context().query_devices():
            sys.exit('No RealSense camera found. Is the D435 plugged into a USB 3 port?')
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, FPS)
        prof = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        self.dist = np.array(intr.coeffs, float)
        for _ in range(15):                     # let auto exposure settle
            self.pipe.wait_for_frames()

    def read(self):
        """(colour image BGR, depth image in metres or None)"""
        fs = self.align.process(self.pipe.wait_for_frames())
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        depth = np.asanyarray(d.get_data()).astype(float) * self.depth_scale if d else None
        return np.asanyarray(c.get_data()).copy(), depth

    def stop(self):
        self.pipe.stop()


# ----------------------------------------------------------------------------- helpers
def draw_overlay(img, status):
    """Outline markers: green = usable, orange = cut by the image edge or not a board ID."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cal.ARUCO_DICT))
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    h, w = img.shape[:2]
    m, good = cal.EDGE_MARGIN_PX, set()
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            uv = c.reshape(4, 2)
            ok = i in cal.MARKER_IDS and not (np.any(uv < m) or np.any(uv[:, 0] > w - m) or np.any(uv[:, 1] > h - m))
            col = GREEN if ok else ORANGE
            cv2.polylines(img, [uv.astype(np.int32)], True, col, 3)
            cv2.putText(img, f'ID {i}', tuple(uv[0].astype(int) + [0, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
            if ok:
                good.add(int(i))
    text = f'{len(good)}/4 markers usable {sorted(good)}' + ('  -> click to calibrate' if len(good) == 4 else '')
    cv2.rectangle(img, (0, 0), (w, 44), (30, 30, 30), -1)
    cv2.putText(img, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN if len(good) == 4 else GREY, 2)
    if status:
        cv2.rectangle(img, (0, h - 44), (w, h), (30, 30, 30), -1)
        cv2.putText(img, status, (12, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREY, 2)
    return img


def depth_check(depth, K, centres_cam):
    """Distance to each marker from the D435 depth image vs. from the ArUco pose."""
    if depth is None:
        return []
    lines = []
    for i, p in centres_cam.items():
        u, v = (K @ (p / p[2]))[:2].astype(int)
        patch = depth[max(0, v - 4):v + 5, max(0, u - 4):u + 5]
        patch = patch[patch > 0]
        if len(patch) < 10:
            continue
        z = np.median(patch)
        lines.append(f'marker {i}: distance from ArUco {p[2]:.4f} m, from depth {z:.4f} m '
                     f'(diff {(p[2] - z) * 1e3:+.1f} mm)')
    return lines


def fk_check(robot, q, O_T_EE):
    """Our model's hand TCP vs. Franka's own O_T_EE."""
    import pinocchio as pin
    pin.framesForwardKinematics(robot.model, robot.data, robot.full_q(q))
    ours = robot.data.oMf[robot.model.getFrameId('fr3_hand_tcp')]
    dp = np.linalg.norm(ours.translation - O_T_EE[:3, 3]) * 1e3
    dang = np.degrees(np.linalg.norm(pin.log3(ours.rotation.T @ O_T_EE[:3, :3])))
    return f'our FK vs Franka O_T_EE: {dp:.2f} mm, {dang:.3f} deg'


def calibrate(args, robot, cam, arm, frames):
    """frames: list of (image, depth, q, O_T_EE). Returns a status line for the window."""
    qs = np.array([q for _, _, q, _ in frames])
    moved = np.max(qs.max(0) - qs.min(0))
    if moved > STILL_RAD:
        print(f'The arm moved {moved:.4f} rad during the capture: hold it still and click again.')
        return 'arm moved during capture - click again'
    dets = [cal.detect_markers(img, cam.K, cam.dist, args.marker_size) for img, _, _, _ in frames]
    avg = cal.average_detections(dets)
    missing = [i for i in cal.MARKER_IDS if i not in avg]
    if missing:
        print(f'Markers {missing} not (reliably) in view: move the arm so all 4 are green, then click again.')
        return f'markers {missing} not in view - click again'
    q = qs.mean(0)
    points, log = cal.markers_in_base(robot, dets, q)
    result = cal.report(points, log)
    checks = depth_check(frames[-1][1], cam.K, {i: avg[i][0] for i in cal.MARKER_IDS})
    if frames[-1][3] is not None:
        checks.append(fk_check(robot, q, frames[-1][3]))
    print('\nHardware checks:')
    for c in checks or ['(no depth image and no robot connection: checks skipped)']:
        print('  ' + c)
    print('  note: hand->camera comes from the CAD mount model; a hand-eye calibration removes that error.')
    cal.save_yaml(result, args.out, q)
    n = result['normal']
    return f'saved - normal [{n[0]:+.3f} {n[1]:+.3f} {n[2]:+.3f}], click to redo'


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', default='172.16.0.2', help='robot IP (FCI)')
    ap.add_argument('--joints', type=float, nargs=7, metavar='Q',
                    help='use these joint angles [rad] instead of reading them from the robot')
    ap.add_argument('--marker-size', type=float, required=True, help='black square side in metres, measured on the printout')
    ap.add_argument('--frames', type=int, default=FRAMES, help='images averaged per calibration')
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1, help='hand screw hole the mount is on')
    ap.add_argument('--out', default=os.path.join(cal.PROJECT, 'board_calibration.yaml'))
    ap.add_argument('--once', action='store_true', help='no window: calibrate from where the arm is now and exit')
    args = ap.parse_args()
    if not 0.02 < args.marker_size < 0.30:
        sys.exit('--marker-size is in metres (e.g. 0.050 for 50 mm)')

    robot = cal.Robot(camera_side=args.camera_side)
    arm = Arm(args)
    if args.ip == 'fake':                       # MuJoCo fake pylibfranka: its wrist camera, no window
        import occ_map
        cam, args.once = occ_map.SimD435(arm.robot.w), True
    else:
        cam = Camera()
    if args.once:
        try:
            frames = [(*cam.read(), *arm.read()) for _ in range(args.frames)]
            status = calibrate(args, robot, cam, arm, frames)
        finally:
            cam.stop()
        sys.exit(0 if status.startswith('saved') else status)
    clicked = []
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, lambda ev, *_: clicked.append(1) if ev == cv2.EVENT_LBUTTONDOWN else None)
    status, capture = 'position the arm so all 4 markers are green, then click', None
    print('Live view open. Click in the window (or press Space) to calibrate, q / Esc to quit.')
    try:
        while True:
            img, depth = cam.read()
            if capture is not None:
                q, T_ee = arm.read()
                capture.append((img.copy(), depth, q, T_ee))
                status = f'capturing {len(capture)}/{args.frames} - hold still'
                if len(capture) >= args.frames:
                    status = calibrate(args, robot, cam, arm, capture)
                    capture = None
            cv2.imshow(WINDOW, draw_overlay(img, status))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if (clicked or key in (ord(' '), 13)) and capture is None:
                print('\nCapturing ...')
                capture = []
            clicked.clear()
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
