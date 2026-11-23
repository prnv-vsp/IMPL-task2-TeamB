"""contracts.Runner on Pranav's impedance control: MuJoCo simulation ("sim") or the real FR3 ("real").

A job runs in a background thread: plan (erasebot.robot.plans) -> his 1 kHz control loop with its safety checks.
The UI polls status(); stop() ends the motion cleanly through the loop's normal finish.

In the simulation the tool is always the duster model (fixed in the hand), for the pen too: the contact point is
the same, only the look differs. Where the tool really touched the board is copied onto the simulated board
(erasebot.fakes.FakeBoardWorld), so the simulated camera sees what the sim drew or wiped.
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace

import numpy as np

from ..contracts import Job, RunStatus
from . import link
from .plans import MotionSettings, strokes_plan, work_area_uv

CONTACT_HEIGHT = 0.001        # m: below this (and pushing) the tool counts as touching the board
CONTACT_FORCE = 0.3           # N
STATUS_EVERY = 20             # ticks (ms of robot time) between status updates
VIEW_FPS = 10                 # sim only: default frame rate of the 3D view in the app
VIEW_SIZE = (480, 720)        # height, width of the 3D view
PEN_WIDTH_MM = 2.5            # trace width a pen leaves (for the simulated board)

# Tool tip below the Franka Hand TCP on the REAL robot (the sim uses the duster model for both).
TOOL_TIP_BELOW_TCP = {"pen": 0.090, "eraser": None}      # pen: MEASURE; eraser: Pranav's DUSTER_PAD_BELOW_TCP


class ImpedanceRunner:
    def __init__(self, backend: str, world=None, speed: float = 2.0):
        if backend not in ("sim", "real"):
            raise ValueError(backend)
        self.backend = backend
        self.world = world                 # simulated board for the fake camera (sim only), or None
        self.speed = speed                 # sim only: robot seconds per wall second; 0 = as fast as possible
        self._lock = threading.Lock()
        self._status = RunStatus()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._view: bytes | None = None       # sim only: newest 3D view, JPEG

    # ---------------------------------------------------------------- Runner contract
    def start(self, job: Job) -> None:
        with self._lock:
            if self._status.state == "running":
                raise RuntimeError("A job is already running.")
            # fail early, in the UI thread, if a part is missing
            link.core()
            if self.backend == "real":           # one FCI client at a time: end the read-only pose view
                from .pose import MONITOR
                MONITOR.stop()
            link.sim_robot_class() if self.backend == "sim" else link.franka_robot_class()
            link.board_for(job.board, self.backend)
            self._stop.clear()
            self._status = RunStatus(state="running", message="preparing", log=[f"start {job.name}"])
            self._thread = threading.Thread(target=self._run, args=(job,), name=f"runner-{self.backend}",
                                            daemon=True)
            self._thread.start()

    def status(self) -> RunStatus:
        with self._lock:
            return replace(self._status, log=list(self._status.log))

    def stop(self) -> None:
        self._stop.set()

    def sim_view(self) -> bytes | None:
        """The newest image of the MuJoCo scene (JPEG), while and after a sim job; None for the real robot."""
        with self._lock:
            return self._view

    # ---------------------------------------------------------------- the job
    def _update(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self._status, k, v)

    def _log(self, line):
        with self._lock:
            self._status.log.append(line)

    def _run(self, job: Job):
        t_wall = time.time()
        try:
            config, Board, Safety, run, report, CartesianImpedance = link.core()
            board = link.board_for(job.board, self.backend)
            st = job.settings
            tool = "eraser" if any(s.tool == "eraser" for s in job.strokes.strokes) else "pen"
            speed = float(st.extra.get("sim_speed", self.speed))
            robot = self._robot(job, tool, board, config)
            s0 = robot.read_state() if self.backend == "sim" else robot.read_once()
            strokes = job.strokes.strokes
            ms = MotionSettings(push_n=st.force_n, speed=st.speed_mm_s / 1000, travel=st.travel_mm_s / 1000,
                                lift=st.lift_mm / 1000, entry=config.ENTRY_HEIGHT,
                                press_s=0.4 if tool == "pen" else config.PRESS_TIME,
                                depth=0.005 if tool == "pen" else 0.002)
            if self.backend == "real":
                scale = config.REAL["speed_scale"]
                ms.speed, ms.travel, ms.vertical = ms.speed * scale, ms.travel * scale, ms.vertical * scale
            plan = strokes_plan(job.board, board, strokes, s0.ee_pos, s0.ee_rot, ms)
            u_range, v_range = work_area_uv(job.board, strokes, pad_m=0.03 if tool == "eraser" else 0.0)
            safety = Safety(board, u_range=u_range, v_range=v_range)
            if self.backend == "sim":
                ctrl = CartesianImpedance(s0.q, gain_scale=1.0, ki=config.KI_TRANS)
            else:
                ctrl = CartesianImpedance(s0.q, gain_scale=config.REAL["gain_scale"], ki=config.REAL["ki"],
                                          rot_gain_scale=config.REAL["rot_gain_scale"])
            self._log(f"{len(strokes)} strokes, plan {plan.duration:.1f} s, {tool}, {st.force_n:g} N")
            self._update(message="running")

            tap = _Tap(robot)
            view = _View(robot, board, job.board) if self.backend == "sim" and st.extra.get("sim_view", True) else None
            view_every = 1.0 / max(1.0, float(st.extra.get("sim_fps", VIEW_FPS)))
            last_view = [0.0]
            window = None
            if self.backend == "sim" and st.extra.get("sim_window"):
                from .sim_window import SimWindow
                window = SimWindow(board, s0.q)
            trace = _Trace(self.world, job, tool, board) if self.world is not None else None
            t0 = time.perf_counter()
            f_filt = [0.0]

            def on_tick(i):
                if self._stop.is_set():
                    return False
                s = tap.last
                if s is not None:
                    f_filt[0] += 0.05 * (abs(float(s.f_ext @ board.normal)) - f_filt[0])
                if i % STATUS_EVERY:
                    return None
                t = robot.time()
                x, y, h = _ui_xyh(job.board, board, s.ee_pos)
                down = h < CONTACT_HEIGHT and f_filt[0] > CONTACT_FORCE
                if trace is not None:
                    trace.add(x, y, down)
                k = plan.stroke_at(t)
                self._update(progress=min(t / plan.duration, 1.0), tool_xy_mm=(x, y), tool_down=down,
                             force_n=f_filt[0], stroke_index=max(k, 0) + 1,
                             message=f"stroke {max(k, 0) + 1}/{len(strokes)}")
                if window is not None:
                    if not window.is_running() and t > 5.0:             # closed by the user (after start-up)
                        return False
                    window.send(robot.data.qpos)
                if view is not None and time.perf_counter() - last_view[0] > view_every:
                    last_view[0] = time.perf_counter()
                    img = view.render()
                    if img is not None:
                        with self._lock:
                            self._view = img
                if self.backend == "sim" and speed > 0:                 # pace the sim for the live view
                    lag = t / speed - (time.perf_counter() - t0)
                    if lag > 0:
                        time.sleep(lag)
                return None

            try:
                log, reason = run(tap, plan, ctrl, board, safety=safety, on_tick=on_tick)
            finally:
                if window is not None:
                    window.close(keep_open=True)                         # the user closes it when done
            if view is not None:
                img = view.render()
                if img is not None:
                    with self._lock:
                        self._view = img
                view.close()
            if trace is not None:
                trace.flush()
            if reason.startswith("stopped"):
                reason = "stopped by the user"
            push = st.force_n if tool == "eraser" else None
            summary = report(log, board, push) if len(log["t"]) else "no samples"
            for line in summary.splitlines():
                self._log(line)
            state = "done" if reason == "done" else ("stopped" if "user" in reason else "error")
            self._update(state=state, progress=1.0 if state == "done" else self._status.progress,
                         tool_down=False, message=f"{reason} ({time.time() - t_wall:.0f} s)")
        except Exception as exc:                 # never leave the UI waiting on a dead thread
            self._update(state="error", tool_down=False, message=f"{type(exc).__name__}: {exc}")

    def _robot(self, job, tool, board, config):
        if self.backend == "sim":                 # the simulated arm starts at the home pose
            from . import home
            return link.sim_robot_class()(board, q0=home.q_rad(home.load()["q_deg"]))
        FrankaRobot = link.franka_robot_class()
        if job.settings.extra.get("station", {}).get("held_tool") != (job.settings.pen if tool == "pen" else tool):
            raise RuntimeError(f"The gripper does not hold the {tool} (Station mode: 'In the gripper now'). "
                               "Pick and place comes next.")
        robot = FrankaRobot(job.settings.robot_ip)
        tip = TOOL_TIP_BELOW_TCP[tool]
        if tip is not None:                       # his FrankaRobot sets the duster pad as EE: switch to the pen tip
            T = np.eye(4)
            T[2, 3] = tip
            robot.robot.set_EE(np.asarray(T, float).reshape(-1, order="F").tolist())
        return robot


class _Tap:
    """Passes everything to the robot and keeps the last state for the status thread."""

    def __init__(self, robot):
        self._robot, self.last = robot, None

    def read_state(self):
        self.last = self._robot.read_state()
        return self.last

    def __getattr__(self, name):
        return getattr(self._robot, name)


def _ui_xyh(geometry, board, p_base):
    u, v, h = board.to_board(p_base)
    x, y = geometry.from_drawing(u, v)
    return float(x), float(y), float(h)


class _Trace:
    """Copies where the tool touched the board onto the simulated board, a piece at a time."""

    def __init__(self, world, job, tool, board):
        from ..drawing.strokes import Stroke, StrokeList
        self._world, self._tool = world, tool
        self._width = float(job.settings.extra.get("eraser_width_mm", 35.0))
        self._Stroke, self._StrokeList, self._geometry = Stroke, StrokeList, job.board
        self._pts: list[tuple[float, float]] = []

    def add(self, x, y, down):
        if down:
            self._pts.append((x, y))
            if len(self._pts) >= 10:              # live: hand over every ~0.2 s of contact
                self.flush(keep_last=True)
        elif self._pts:
            self.flush()

    def flush(self, keep_last=False):
        pts = self._pts
        if len(pts) >= 2 or (pts and self._tool == "eraser"):
            if self._tool == "eraser":
                self._world.erase_path(pts if len(pts) > 1 else pts * 2, self._width)
            else:
                g = self._geometry
                self._world.draw_strokes(self._StrokeList(g.width_mm, g.height_mm, None,
                                                          [self._Stroke(points=list(pts))]), PEN_WIDTH_MM)
        self._pts = pts[-1:] if keep_last else []


class _View:
    """Offscreen MuJoCo render of the sim, looking at the board from the far side (the robot faces the camera)."""

    def __init__(self, robot, board, geometry):
        import mujoco
        self._mj, self._robot = mujoco, robot
        try:
            vis = robot.model.vis.global_                  # the offscreen buffer must fit the image
            vis.offheight, vis.offwidth = max(vis.offheight, VIEW_SIZE[0]), max(vis.offwidth, VIEW_SIZE[1])
            self._renderer = mujoco.Renderer(robot.model, *VIEW_SIZE)
        except Exception:                      # no OpenGL here: run without the view
            self._renderer = None
            return
        cam = mujoco.MjvCamera()
        u, v = geometry.to_drawing(geometry.width_mm / 2, geometry.height_mm / 2)
        centre = board.to_base(float(u), float(v), 0.0)
        base_xy = np.zeros(2)
        away = centre[:2] - base_xy
        away = away / (np.linalg.norm(away) or 1.0)
        cam.lookat[:] = (centre + np.r_[-away * 0.15, 0.10])           # between the board and the robot
        cam.distance = 1.5
        # azimuth = viewing direction: from beyond the board back towards the robot, a little from the side
        cam.azimuth = float(np.degrees(np.arctan2(-away[1], -away[0]))) + 30.0
        cam.elevation = -35.0
        self._cam = cam

    def render(self) -> bytes | None:
        if self._renderer is None:
            return None
        import cv2
        try:
            self._renderer.update_scene(self._robot.data, camera=self._cam)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 80])
            return buf.tobytes() if ok else None
        except Exception:
            return None

    def close(self):
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
