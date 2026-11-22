#!/usr/bin/env python3
"""Live colour feed from the Intel RealSense D435 (real hardware, no ROS needed).

    pip install pyrealsense2            # once
    python3 camera_view.py              # q or Esc to quit

Don't run it while the ROS realsense2_camera driver is running: only one program can
open the camera at a time.
"""
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 1280, 720, 30
WINDOW = 'D435 colour (q / Esc to quit)'


def main():
    if not rs.context().query_devices():
        sys.exit('No RealSense camera found. Is the D435 plugged into a USB 3 port?')

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipeline.start(config)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = pipeline.wait_for_frames().get_color_frame()
            if frame:
                cv2.imshow(WINDOW, np.asanyarray(frame.get_data()))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
