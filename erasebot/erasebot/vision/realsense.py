"""Intel RealSense D435 colour stream as a contracts.Camera (pyrealsense2, no ROS).

A background thread keeps the newest frame, so the UI never waits for the camera. Each CameraFrame carries the
colour intrinsics (K, distortion). T_base_camera stays None here: the camera pose comes from the robot pose and the
hand-eye calibration, which the robot backend adds.

Only one program can open the camera at a time (close realsense-viewer or a ROS driver first).
"""
from __future__ import annotations

import atexit
import threading
import time

import numpy as np

from ..contracts import CameraFrame

WIDTH, HEIGHT, FPS = 1280, 720, 30


class RealSenseCamera:
    def __init__(self, width: int = WIDTH, height: int = HEIGHT, fps: int = FPS, serial: str | None = None):
        import pyrealsense2 as rs
        if not rs.context().query_devices():
            raise RuntimeError("No RealSense camera found. Is the D435 plugged into a USB 3 port?")
        self._rs = rs
        self._pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        profile = self._pipeline.start(config)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
        self.dist = np.array(intr.coeffs, float)
        self.name = profile.get_device().get_info(rs.camera_info.name)
        self._lock = threading.Lock()
        self._frame: CameraFrame | None = None
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="realsense", daemon=True)
        self._thread.start()
        atexit.register(self.close)          # librealsense crashes if Python exits while it still streams

    def _loop(self):
        while not self._stop.is_set():
            try:
                frames = self._pipeline.wait_for_frames(2000)
                color = frames.get_color_frame()
                if not color:
                    continue
                image = np.asanyarray(color.get_data()).copy()
                frame = CameraFrame(image=image, stamp=time.time(), K=self.K, dist=self.dist, source=self.name)
                with self._lock:
                    self._frame, self._error = frame, None
            except Exception as exc:                 # unplugged, USB hiccup: keep trying, report it
                with self._lock:
                    self._error = str(exc)
                time.sleep(0.5)

    def read(self) -> CameraFrame | None:
        with self._lock:
            if self._error and (self._frame is None or time.time() - self._frame.stamp > 3):
                raise RuntimeError(f"RealSense: {self._error}")
            return self._frame

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join(timeout=3)
        try:
            self._pipeline.stop()
        except Exception:
            pass
