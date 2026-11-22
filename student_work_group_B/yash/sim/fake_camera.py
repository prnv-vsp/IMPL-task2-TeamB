#!/usr/bin/env python3
"""Fake wrist D435 for the simulation (no real camera, no physics).

Looks up where the camera is (TF: base -> camera_color_optical_frame, published by
robot_state_publisher from the simulated joint states), renders the 4 ArUco markers
lying on the board as the camera would see them, and publishes them the way the
RealSense driver does:
    /camera/camera/color/image_raw     sensor_msgs/Image (rgb8)
    /camera/camera/color/camera_info   sensor_msgs/CameraInfo
    /board_markers                     visualization_msgs/MarkerArray (RViz)

Parameters: marker_size [m], marker_xy (8 numbers: x0 y0 x1 y1 x2 y2 x3 y3),
            board_plane (a b c of z = a x + b y + c), rate [Hz].
"""
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener
from cv_bridge import CvBridge

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import aruco_render as ar  # noqa: E402

CAMERA_FRAME = 'camera_color_optical_frame'
PAPER = 0.0001   # markers are printed on paper lying on the board


def quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class FakeCamera(Node):
    def __init__(self):
        super().__init__('fake_d435')
        self.size = self.declare_parameter('marker_size', 0.050).value
        xy = self.declare_parameter('marker_xy', [0.15, -0.55, 0.60, -0.55, 0.60, -0.25, 0.15, -0.25]).value
        a, b, c = self.declare_parameter('board_plane', [0.0, 0.0, -0.010]).value
        rate = self.declare_parameter('rate', 10.0).value
        self.centres, self.ex, self.ey = ar.board_layout(np.reshape(xy, (4, 2)), (a, b, c + PAPER))
        self.K, self.W, self.H = ar.d435_intrinsics()
        self.rng = np.random.default_rng()
        self.bridge = CvBridge()

        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.pub_img = self.create_publisher(Image, '/camera/camera/color/image_raw', 2)
        self.pub_info = self.create_publisher(CameraInfo, '/camera/camera/color/camera_info', 2)
        self.pub_markers = self.create_publisher(MarkerArray, '/board_markers', 1)
        self.create_timer(1.0 / rate, self.tick)
        self.create_timer(1.0, self.publish_markers)
        self.get_logger().info(f'fake D435 ready: {len(self.centres)} markers of {self.size*1e3:.0f} mm on '
                               f'z = {a:+.4f} x {b:+.4f} y {c:+.4f}')

    def tick(self):
        try:
            tf = self.tf.lookup_transform('base', CAMERA_FRAME, Time())
        except Exception:   # robot_state_publisher not up yet
            return
        t = tf.transform.translation
        R = quat_to_R(tf.transform.rotation)
        img = ar.render(R, np.array([t.x, t.y, t.z]), self.K, self.W, self.H,
                        self.centres, self.ex, self.ey, self.size, self.rng)
        stamp = self.get_clock().now().to_msg()

        # cv_bridge: assigning raw bytes to msg.data takes ~0.17 s per frame in rclpy, which
        # starves the TF listener (same thread) and makes images show stale poses.
        msg = self.bridge.cv2_to_imgmsg(np.repeat(img[:, :, None], 3, axis=2), 'rgb8')
        msg.header.stamp, msg.header.frame_id = stamp, CAMERA_FRAME
        self.pub_img.publish(msg)

        info = CameraInfo()
        info.header = msg.header
        info.height, info.width, info.distortion_model = self.H, self.W, 'plumb_bob'
        info.d = [0.0] * 5
        info.k = self.K.ravel().tolist()
        info.r = np.eye(3).ravel().tolist()
        info.p = np.c_[self.K, np.zeros(3)].ravel().tolist()
        self.pub_info.publish(info)

    def publish_markers(self):
        arr = MarkerArray()
        R = np.c_[self.ex, self.ey, np.cross(self.ex, self.ey)]
        qw = np.sqrt(max(1e-12, 1 + np.trace(R))) / 2
        q = [(R[2, 1] - R[1, 2]) / (4 * qw), (R[0, 2] - R[2, 0]) / (4 * qw), (R[1, 0] - R[0, 1]) / (4 * qw), qw]
        for i, c in self.centres.items():
            for k, (typ, z, scale, rgb) in enumerate([(Marker.CUBE, 0.0005, (self.size, self.size, 0.001), (0, 0, 0)),
                                                       (Marker.TEXT_VIEW_FACING, 0.03, (0, 0, 0.04), (1, 0.2, 0.2))]):
                m = Marker()
                m.header.frame_id, m.ns, m.id, m.type = 'base', 'aruco', 10 * i + k, typ
                m.pose.position.x, m.pose.position.y, m.pose.position.z = float(c[0]), float(c[1]), float(c[2] + z)
                m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q)
                m.scale.x, m.scale.y, m.scale.z = map(float, scale)
                m.color.r, m.color.g, m.color.b, m.color.a = (*map(float, rgb), 1.0)
                m.text = f'ID {i}'
                arr.markers.append(m)
        self.pub_markers.publish(arr)


def main():
    rclpy.init()
    rclpy.spin(FakeCamera())


if __name__ == '__main__':
    main()
