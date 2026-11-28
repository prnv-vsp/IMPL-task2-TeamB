"""Video of a MuJoCo run (fake pylibfranka): the 3D scene, the wrist D435's live feed, the 6-axis force
of the held tool's tip on the board, and the current step. Enable with FAKE_FRANKA_RECORD=<video.webm>;
run_all.py sets the step label (world.label).

    1920 x 720 at 25 frames per second of SIM time (real time when played back):
    +------------------------------+-------------+
    | scene (free camera)          | wrist D435  |
    | step, time, tool, force      +-------------+
    |                              | 6-axis force|
    +------------------------------+-------------+
"""
import cv2
import mujoco
import numpy as np

import config as C
from sim_camera import WristCamera

FPS = 25
AXES = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
COLS = ((60, 60, 220), (60, 170, 60), (220, 110, 40)) * 2          # BGR: x red, y green, z blue


class Recorder:
    def __init__(self, world, path, window_s=10.0):
        self.w, self.path, self.window_s = world, path, window_s
        if world.wrist_cam is None:
            world.wrist_cam = WristCamera(world.m, world.d)            # the one renderer of this process
        self.cam = world.wrist_cam
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = [0.40, -0.06, 0.10]
        self.view.distance, self.view.azimuth, self.view.elevation = 1.25, 200.0, -35.0
        codec = 'VP80' if str(path).endswith('.webm') else 'mp4v'   # .webm plays in stock Ubuntu players
        self.out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (1920, 720))
        self.next_frame, self.next_force, self.frames = 0.0, 0.0, 0
        self.t, self.f = [], []

    def tick(self):
        """Called after every physics step."""
        t = self.w.d.time
        if t >= self.next_force:                                       # 100 Hz force samples
            self.next_force = t + 0.01
            self.t.append(t)
            self.f.append(self._tip_wrench())
            while self.t and self.t[-1] - self.t[0] > self.window_s:
                self.t.pop(0)
                self.f.pop(0)
        if t >= self.next_frame:
            self.next_frame = t + 1.0 / FPS
            self._frame()

    def _tip_wrench(self):
        """Force / torque of the held tool's tip on the board (base frame): minus what the board does to
        the robot (O_F_ext_hat_K, torque about the end effector), torque moved to the tip."""
        w = self.w.ext_wrench()
        F, M = w[:3], w[3:]
        ee = self.w.ee()[:3, 3]
        held = self.w.held
        name = None if held is None else (f'{held}_tcp' if self.w.station else 'tcp')
        tip = ee if name is None else self.w.d.site_xpos[self.w.m.site(name).id]
        return -np.concatenate([F, M - np.cross(tip - ee, F)])

    def _frame(self):
        w = self.w
        if w.ink is not None and w.ink.changed:                         # the board as it is now
            w.ink.sync()
            self.cam.refresh(w.ink.tex_id)
        scene = cv2.cvtColor(self.cam.render_view(self.view), cv2.COLOR_RGB2BGR)
        wrist = cv2.resize(cv2.cvtColor(self.cam.capture(), cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_AREA)
        img = np.zeros((720, 1920, 3), np.uint8)
        img[:, :1280] = scene
        img[:360, 1280:] = wrist
        img[360:, 1280:] = self._force_panel()
        cv2.line(img, (1280, 0), (1280, 720), (40, 40, 40), 2)
        cv2.line(img, (1280, 360), (1920, 360), (40, 40, 40), 2)
        cv2.putText(img, 'wrist D435 (live)', (1292, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        label = getattr(w, 'label', '')
        f = self.f[-1] if self.f else np.zeros(6)
        lines = [label, f't = {w.d.time:6.1f} s   tool: {w.held or "none"}   '
                        f'tip on board: {np.linalg.norm(f[:3]):5.2f} N']
        cv2.rectangle(img, (0, 0), (1280, 78), (30, 30, 30), -1)
        for k, s in enumerate(lines):
            cv2.putText(img, s, (14, 32 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.85 if k == 0 else 0.7,
                        (255, 255, 255) if k == 0 else (200, 200, 200), 2)
        self.out.write(img)
        self.frames += 1

    def _force_panel(self):
        p = np.full((360, 640, 3), 245, np.uint8)
        cv2.putText(p, f'force of the {self.w.held or "tool"} tip on the board (6 axes, last {self.window_s:.0f} s)',
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
        if len(self.f) < 2:
            return p
        t, f = np.array(self.t), np.array(self.f)
        for k in range(6):
            x0, y0 = 10 + (k % 3) * 210, 34 + (k // 3) * 162
            wdt, hgt = 200, 150
            cv2.rectangle(p, (x0, y0), (x0 + wdt, y0 + hgt), (210, 210, 210), 1)
            v = f[:, k]
            span = max(np.ptp(v), 1.0 if k < 3 else 0.02)
            lo = v.min() - 0.1 * span
            hi = lo + 1.2 * span
            if lo < 0 < hi:                                             # zero line
                yz = int(y0 + hgt - (0 - lo) / (hi - lo) * hgt)
                cv2.line(p, (x0, yz), (x0 + wdt, yz), (190, 190, 190), 1)
            xs = x0 + (t - t[-1] + self.window_s) / self.window_s * wdt
            ys = y0 + hgt - (v - lo) / (hi - lo) * hgt
            cv2.polylines(p, [np.column_stack([xs, ys]).astype(np.int32)], False, COLS[k], 2)
            unit = 'N' if k < 3 else 'Nm'
            cv2.putText(p, f'{AXES[k]} {v[-1]:+.2f} {unit}', (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLS[k], 2)
        return p

    def close(self):
        if self.out is not None:
            self.out.release()
            self.out = None
            print(f'[recorder] {self.frames} frames ({self.frames / FPS:.0f} s) -> {self.path}', flush=True)
