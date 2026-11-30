"""contracts.Runner on Pranav's impedance control: MuJoCo simulation ("sim") or the real FR3 ("real").

A job runs in a background thread: plan (erasebot.robot.plans) -> his 1 kHz control loop with its safety checks.
The UI polls status(); stop() ends the motion cleanly through the loop's normal finish.

In the simulation the tool is always the duster model (fixed in the hand), for the pen too: the contact point is
the same, only the look differs. Where the tool really touched the board is copied onto the simulated board
(erasebot.fakes.FakeBoardWorld), so the simulated camera sees what the sim drew or wiped.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..contracts import Job, RunStatus
from . import link
from .plans import MotionSettings, strokes_plan, work_area_uv

RUN_LOG = Path(__file__).resolve().parents[2] / "logs" / "robot_runs.log"
CONTACT_HEIGHT = 0.001        # m: below this (and pushing) the tool counts as touching the board
CONTACT_FORCE = 0.3           # N
STATUS_EVERY = 20             # ticks (ms of robot time) between status updates
FORCE_HISTORY_S = 15.0        # seconds of force kept for the live plot
REAL_TRAVEL_MAX = 0.15        # m/s average for free moves on the real robot (run_square)
REAL_GAIN = 0.5               # stiffness scale (x K_TRANS 800/800/400 N/m), tested on the FR3 2026-11-23
REAL_ROT_GAIN = 0.5           # rotation stiffness scale (x K_ROT 150 Nm/rad), tested on the FR3 2026-11-23
VIEW_FPS = 10                 # sim only: default frame rate of the 3D view in the app
VIEW_SIZE = (480, 720)        # height, width of the 3D view
PEN_WIDTH_MM = 2.5            # trace width a pen leaves (for the simulated board)

# Tool tip below the Franka Hand TCP on the REAL robot (the sim uses the duster model for both).
# pen: MEASURE; eraser: the UI's "Eraser pad below the hand TCP" (job extra eraser_tip_mm), else Pranav's CAD duster
TOOL_TIP_BELOW_TCP = {"pen": 0.175, "eraser": None}   # pen: measured on the FR3 (2026-11-30); the UI's field wins
PEN_FORCE = 10.0                # N, position control: the pen force when none is set
ERASER_FORCE = 10.0             # N, position control: the eraser force when none is set (Yash's erase.py: 10 N)
POSITION_MAX_FORCE = 20.0       # N, position control: force stop along the board normal (UI "Force stop")
POSITION_REFLEX_CART = [30.0, 30.0, 30.0, 25.0, 25.0, 25.0]        # N / Nm, the robot's reflex in position control
POSITION_REFLEX_JOINT_NM = [30.0, 30.0, 28.0, 28.0, 24.0, 20.0, 16.0]
ERASER_TIP_BELOW_TCP = 0.0404   # m, measured by Yash's duster touch-off on the FR3 (2026-11-30); the CAD said 31 mm
TOUCH_POSE_MAX_SPEED = 0.005  # m/s: touch descents in pose control start/stop without a ramp (a velocity step)
TOUCH_POSE_TRAVEL = 0.15      # m/s average between the touch points (min-jerk peak ~0.28 m/s), as drawing's travel
TOUCH_POSE_NEAR = 0.01       # m/s average for the move down to where the descent starts (a too long tool hits there)
TOUCH_MOVE_STOP_N = 4.0       # N: touch, a move in the air stops if the force rises this much (the tool hit something)
TOUCH_DESCENT_STOP_N = 10.0   # N: touch, safety stop in a descent above its in-air value (the plan stops at 3 N)


def tool_tip(tool: str, extra: dict) -> float:
    """Tool tip / eraser pad below the Franka Hand TCP on the real robot (m)."""
    if tool == "eraser":
        if extra.get("eraser_tip_mm"):
            return float(extra["eraser_tip_mm"]) / 1000
        return ERASER_TIP_BELOW_TCP
    if extra.get("pen_tip_mm"):
        return float(extra["pen_tip_mm"]) / 1000
    return TOOL_TIP_BELOW_TCP["pen"]


ERASER_DESCENT_SCALE = 0.5      # eraser: down to the board at half the speed (vertical moves and the final creep)


def _need_eraser_plane(job, dry) -> None:
    """Erasing on the robot needs the plane the eraser touched: on the camera / pen plane the pad meets the board
    tens of mm early (lab PC 2026-11-30: 34 mm, force stop at 20 N)."""
    if not dry and job.board.T_base_drawing_eraser is None:
        raise RuntimeError("Not started: no eraser plane. Calibrate the eraser (Board -> Touch calibration -> Eraser "
                           "-> Touch on the robot, or 'Load the last eraser calibration') and press 'Use the touched "
                           "plane for erasing'.")


def _reset_ee(robot) -> None:
    """EE back to the hand TCP (Desk's "Franka Hand"): our jobs set it to the pen tip / eraser pad, and it stays set
    in the robot after the job; Yash's scripts read O_T_EE as the hand TCP (they were 90 mm off after a UI job)."""
    r = getattr(robot, "robot", robot)
    if r is None or not hasattr(r, "set_EE"):
        return
    try:
        r.set_EE(np.eye(4).reshape(-1, order="F").tolist())
    except Exception:
        pass


def _eraser_descent(ms) -> None:
    """The eraser goes down to the board (and up) at half the pen's speed: its pad has no spring, the board is met
    with the robot's full stiffness."""
    ms.vertical *= ERASER_DESCENT_SCALE
    ms.approach_speed *= ERASER_DESCENT_SCALE


def _corners(ms, extra) -> None:
    """Position control: how the strokes' corners are driven (the pose controller rejects a velocity jump).
    "smooth" (default): rounded corners + a speed profile, no stop; "stop": a stop at every point (DrawBot style)."""
    if extra.get("position_corners", "smooth") == "stop":
        ms.stop_at_points = True
    else:
        ms.smooth = True
        ms.corner_cut = float(extra.get("corner_cut_mm", 0.8)) / 1000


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
        self.result = None                     # touch jobs: the TouchResult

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
            return replace(self._status, log=list(self._status.log), forces=list(self._status.forces))

    def stop(self) -> None:
        self._stop.set()

    def sim_view(self) -> bytes | None:
        """The newest image of the MuJoCo scene (JPEG), while and after a sim job; None for the real robot."""
        view = getattr(self, "_current_view", None)
        if view is not None:
            return view.image()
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
        if job.settings.extra.get("mode") == "relative_square":
            return self._run_relative(job)
        if job.settings.extra.get("mode") == "home":
            return self._run_home(job)
        if job.settings.extra.get("mode") == "pick":
            return self._run_pick(job)
        if self.backend == "real" and job.settings.extra.get("mode") in ("eraser_calib", "pen_calib"):
            return self._run_eraser_script(job)
        if self.backend == "real" and job.settings.extra.get("mode") == "touch":
            return self._run_touch_pose(job)
        if (self.backend == "real" and job.settings.extra.get("control_mode") == "position"
                and job.settings.extra.get("mode") != "touch"):
            return self._run_position(job)
        t_wall = time.time()
        robot = None
        try:
            config, Board, Safety, run, report, CartesianImpedance = link.core()
            st = job.settings
            touch = st.extra.get("mode") == "touch"
            dry = bool(st.extra.get("dry_run")) and not touch
            self.result = None
            tool = st.tool if touch else ("eraser" if any(s.tool == "eraser" for s in job.strokes.strokes) else "pen")
            if self.backend == "real" and tool == "eraser" and not touch:
                _need_eraser_plane(job, dry)
            board = link.board_for(job.board, self.backend, tool)
            speed = float(st.extra.get("sim_speed", self.speed))
            # hold the last point before finishing: soft gains settle slowly (run_square: 1.5 s; 0.5 s ended
            # the run while the arm was still moving)
            real_ctrl = self.backend == "real" or bool(st.extra.get("sim_use_real_controller"))
            settle = float(st.extra.get("real_settle_s", 1.5)) if real_ctrl else 0.5
            self._update(message="connecting to the robot (FCI)" if self.backend == "real"
                         else "building the simulation")
            t_conn = time.time()
            robot = self._robot(job, tool, board, config, dry)
            self._log(f"{'connected' if self.backend == 'real' else 'simulation ready'} in {time.time() - t_conn:.1f} s")
            self._update(message="checking and planning the path")
            s0 = robot.read_state() if self.backend == "sim" else robot.read_once()
            if self.backend == "real" and not link.realtime_kernel():
                self._log("WARNING: no real-time kernel: the 1 kHz loop may break off (use the lab PC).")
            strokes = job.strokes.strokes
            ms = MotionSettings(push_n=st.force_n, speed=st.speed_mm_s / 1000, travel=st.travel_mm_s / 1000,
                                lift=st.lift_mm / 1000, entry=config.ENTRY_HEIGHT,
                                press_s=MotionSettings.press_s if tool == "pen" else config.PRESS_TIME,
                                depth=0.005 if tool == "pen" else 0.002,
                                hover=float(st.extra.get("dry_height", 0.05)) if dry else 0.0)
            position = st.extra.get("control_mode") == "position" and not touch
            if position:                                  # sim: position control approximated (stiff spring)
                ms.push_n, ms.depth = 0.0, float(st.extra.get("press_mm", 1.0)) / 1000
                _corners(ms, st.extra)
            if real_ctrl:                                # the real robot, or the sim tuning for it
                scale = float(st.extra.get("real_speed_scale", 1.0))
                ms.speed, ms.travel, ms.vertical = ms.speed * scale, ms.travel * scale, ms.vertical * scale
                # like run_square on the FR3: free moves at most 0.15 m/s average (min-jerk peak ~0.28 m/s);
                # 0.25 m/s peaked at ~0.47 m/s, right under the loop's 0.5 m/s safety stop
                ms.travel = min(ms.travel, REAL_TRAVEL_MAX)
            if tool == "eraser" and not touch:
                _eraser_descent(ms)
            if self.backend == "real":
                _preflight(board, s0, job, strokes if not touch else None, ms, config)
            if touch:
                from .touch import TouchPlan
                plan = TouchPlan(job.board, board, s0.ee_pos, s0.ee_rot,
                                 speed=float(st.extra.get("touch_speed", 0.002)),
                                 f_contact=float(st.extra.get("touch_contact_n", 1.0)),
                                 f_stop=float(st.extra.get("touch_stop_n", 3.0)))
                pts = np.array([job.board.to_drawing(*xy) for _, xy in plan.targets])
                u_range = (float(pts[:, 0].min()) - 0.03, float(pts[:, 0].max()) + 0.03)
                v_range = (float(pts[:, 1].min()) - 0.03, float(pts[:, 1].max()) + 0.03)
            else:
                plan = strokes_plan(job.board, board, strokes, s0.ee_pos, s0.ee_rot, ms)
                u_range, v_range = work_area_uv(job.board, strokes, pad_m=0.03 if tool == "eraser" else 0.0)
            safety = Safety(board, u_range=u_range, v_range=v_range)
            if self.backend == "sim" and position:
                ctrl = CartesianImpedance(s0.q, gain_scale=3.0, ki=config.KI_TRANS)
                self._log(f"simulation of POSITION control (approximated by a stiff spring x3), press "
                          f"{ms.depth * 1000:g} mm, no push force")
            elif self.backend == "sim" and not st.extra.get("sim_use_real_controller"):
                ctrl = CartesianImpedance(s0.q, gain_scale=1.0, ki=config.KI_TRANS)
                self._log("simulation controller: stiffness x1, rotation x1, integral "
                          f"{config.KI_TRANS:g} (sim defaults)")
            else:
                # Defaults = tested on the FR3 (2026-11-23): stiffness x0.5, rotation x0.5, no integral
                gain = float(st.extra.get("real_gain_scale", REAL_GAIN))
                rot = float(st.extra.get("real_rot_gain_scale", REAL_ROT_GAIN))
                ki = float(st.extra.get("real_ki", config.REAL["ki"]))
                ctrl = CartesianImpedance(s0.q, gain_scale=gain, ki=ki, rot_gain_scale=rot)
                self._log(f"{'real robot' if self.backend == 'real' else 'simulation with the real-robot controller'}: "
                          f"stiffness x{gain:g}, rotation x{rot:g}, integral {ki:g}, "
                          f"speed x{float(st.extra.get('real_speed_scale', 1.0)):g}, hold {settle:g} s at the end")
            self._log(f"touch calibration, {len(plan.targets)} points, {tool}, stop at "
                      f"{st.extra.get('touch_stop_n', 3.0)} N" if touch else
                      f"DRY RUN {ms.hover * 1000:.0f} mm above the board, {len(strokes)} strokes, plan "
                      f"{plan.duration:.1f} s, no contact" if dry else
                      f"{len(strokes)} strokes, plan {plan.duration:.1f} s, {tool}, {st.force_n:g} N")
            self._update(forces=[])
            self._log(f"ready to move {time.time() - t_wall:.1f} s after the job started")
            self._update(message="moving to the start")

            tap = _Tap(robot)
            view = (_View(robot, board, job.board, float(st.extra.get("sim_fps", VIEW_FPS)))
                    if self.backend == "sim" and st.extra.get("sim_view", True) else None)
            self._current_view = view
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
                    f_now = abs(float(s.f_ext @ board.normal))
                    f_filt[0] += 0.05 * (f_now - f_filt[0])
                    if touch:
                        plan.observe(robot.time(), s.ee_pos, f_now)
                        if plan.done_at is not None:
                            return False
                if i % STATUS_EVERY:
                    return None
                t = robot.time()
                x, y, h = _ui_xyh(job.board, board, s.ee_pos)
                down = h < CONTACT_HEIGHT and f_filt[0] > CONTACT_FORCE
                if trace is not None:
                    trace.add(x, y, down)
                if touch:
                    k = plan.current_target(t)
                    got = sum(c is not None for c in plan.contacts)
                    msg = (f"touching {plan.targets[k][0]} ({got} contacts so far)" if k >= 0
                           else f"moving ({got}/{len(plan.targets)} contacts)")
                else:
                    k = plan.stroke_at(t)
                    if k < 0:
                        msg = "moving to the start" if t < plan.duration / 2 else "moving away from the board"
                    else:
                        msg = f"stroke {k + 1}/{len(strokes)}" + (" (dry run)" if dry else "")
                with self._lock:
                    fh = self._status.forces
                    fh.append((round(t, 3), round(f_filt[0], 2)))
                    while fh and fh[0][0] < t - FORCE_HISTORY_S:
                        fh.pop(0)
                self._update(progress=min(t / plan.duration, 1.0), tool_xy_mm=(x, y), tool_down=down,
                             force_n=f_filt[0], stroke_index=max(k, 0) + 1, message=msg)
                if window is not None:
                    if not window.is_running() and t > 5.0:             # closed by the user (after start-up)
                        return False
                    window.send(robot.data.qpos)
                if view is not None:
                    view.update(robot.data.qpos)
                if self.backend == "sim" and speed > 0:                 # pace the sim for the live view
                    lag = t / speed - (time.perf_counter() - t0)
                    if lag > 0:
                        time.sleep(lag)
                return None

            try:
                log, reason = run(tap, plan, ctrl, board, safety=safety, on_tick=on_tick, tail=settle)
            finally:
                if window is not None:
                    window.close(keep_open=True)                         # the user closes it when done
            if view is not None:
                view.update(robot.data.qpos)
                view.close()
                with self._lock:
                    self._view = view.image()
                self._current_view = None
            if trace is not None:
                trace.flush()
            if touch and plan.done_at is not None and reason.startswith("stopped"):
                reason = "done"
                self.result = plan.result()
            elif touch:
                self.result = plan.result()
            if reason.startswith("stopped"):
                reason = "stopped by the user"
            push = st.force_n if tool == "eraser" else None
            summary = report(log, board, push) if len(log["t"]) else "no samples"
            if len(log["t"]) > 200:
                summary += "\n" + tremble_text(log, board.normal)
            if self.backend == "real" and state_is_error(reason):
                try:
                    from .pose import errors_text
                    why = errors_text(robot.robot.read_once().last_motion_errors)
                    if why:
                        self._log(f"robot says: {why}")
                        reason += f" | robot: {why}"
                except Exception:
                    pass
            if self.backend == "real" and hasattr(robot, "success_rate"):
                sr = robot.success_rate()
                if sr is not None:
                    summary += (f"\nlibfranka control_command_success_rate {sr:.3f}"
                                + ("  <-- below 0.95: the loop is too slow / jittery" if sr < 0.95 else ""))
            for line in summary.splitlines():
                self._log(line)
            if self.backend == "real" and reason == "done":
                reason = self._home_after(job, robot, tool, reason)
            state = "done" if reason == "done" or reason.startswith("erased") else \
                ("stopped" if "user" in reason else "error")
            self._update(state=state, progress=1.0 if state == "done" else self._status.progress,
                         tool_down=False, message=f"{reason} ({time.time() - t_wall:.0f} s)")
            self._write_log(job, f"{state}: {reason}")
        except Exception as exc:                 # never leave the UI waiting on a dead thread
            self._update(state="error", tool_down=False, message=f"{type(exc).__name__}: {exc}")
            self._write_log(job, f"error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        finally:
            _reset_ee(robot)

    def _run_relative(self, job: Job):
        """Yash's run_square --relative: a square in the horizontal plane at the CURRENT height and orientation,
        starting where the arm is (+x, then +y in the base frame). No board, no calibration. Real robot only."""
        t_wall = time.time()
        try:
            config, Board, Safety, run, report, CartesianImpedance = link.core()
            from run_square import relative_plan             # impedance_sim/run_square.py, as it ran on the FR3
            st = job.settings
            size, speed = float(st.extra.get("size_m", 0.10)), float(st.extra.get("speed_m_s", 0.10))
            settle = float(st.extra.get("real_settle_s", 1.5))
            self._update(message="connecting to the robot (FCI)")
            FrankaRobot = link.franka_robot_class()
            robot = FrankaRobot(st.robot_ip)
            from .pose import recover_if_needed
            recover_if_needed(robot.robot, self._log)
            s0 = robot.read_once()
            plan = relative_plan(s0.ee_pos, s0.ee_rot, size, speed)
            reach = max(float(np.linalg.norm(sg.end)) for sg in plan.segments)
            if reach > config.SAFETY["max_reach"]:
                raise RuntimeError(f"Not started: the square reaches {reach:.2f} m from the base "
                                   f"(> {config.SAFETY['max_reach']} m). Guide the arm closer to the robot.")
            gain = float(st.extra.get("real_gain_scale", REAL_GAIN))
            rot = float(st.extra.get("real_rot_gain_scale", REAL_ROT_GAIN))
            ki = float(st.extra.get("real_ki", 0.0))
            ctrl = CartesianImpedance(s0.q, gain_scale=gain, ki=ki, rot_gain_scale=rot)
            self._log(f"test square (no board): {size * 100:.0f} cm at z = {s0.ee_pos[2]:.3f} m, {speed:.2f} m/s, "
                      f"stiffness x{gain:g}, rotation x{rot:g}, integral {ki:g}, hold {settle:g} s, "
                      f"plan {plan.duration:.1f} s")
            seg_end = np.cumsum([sg.duration for sg in plan.segments])
            tap = _Tap(robot)
            f_filt = [0.0]

            def on_tick(i):
                if self._stop.is_set():
                    return False
                s = tap.last
                if s is not None:
                    f_filt[0] += 0.05 * (float(np.linalg.norm(s.f_ext)) - f_filt[0])
                if i % STATUS_EVERY:
                    return None
                t = robot.time()
                side = min(int(np.searchsorted(seg_end, t)), len(seg_end) - 1)
                with self._lock:
                    fh = self._status.forces
                    fh.append((round(t, 3), round(f_filt[0], 2)))
                    while fh and fh[0][0] < t - FORCE_HISTORY_S:
                        fh.pop(0)
                self._update(progress=min(t / plan.duration, 1.0), force_n=f_filt[0],
                             message=f"test square, side {side + 1}/4" if t < plan.duration else "holding")
                return None

            self._update(forces=[], message="test square, side 1/4")
            log, reason = run(tap, plan, ctrl, None, safety=Safety(None), on_tick=on_tick, tail=settle)
            if reason.startswith("stopped"):
                reason = "stopped by the user"
            if state_is_error(reason):
                try:
                    from .pose import errors_text
                    why = errors_text(robot.robot.read_once().last_motion_errors)
                    if why:
                        reason += f" | robot: {why}"
                except Exception:
                    pass
            for line in (report(log) if len(log["t"]) else "no samples").splitlines():
                self._log(line)
            sr = robot.success_rate() if hasattr(robot, "success_rate") else None
            if sr is not None:
                self._log(f"libfranka control_command_success_rate {sr:.3f}")
            state = "done" if reason == "done" else ("stopped" if "user" in reason else "error")
            self._update(state=state, progress=1.0 if state == "done" else self._status.progress,
                         message=f"{reason} ({time.time() - t_wall:.0f} s)")
            self._write_log(job, f"{state}: {reason}")
        except Exception as exc:
            self._update(state="error", message=f"{type(exc).__name__}: {exc}")
            self._write_log(job, f"error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def _run_home(self, job: Job):
        """Go to the home pose (config/robot_home.json) with the robot's own joint position controller."""
        t_wall = time.time()
        try:
            from . import home
            from .joint_move import MinJerkPath, check, duration
            from .pose import errors_text, recover_if_needed
            st = job.settings
            self._update(message="connecting to the robot (FCI)")
            link.franka_robot_class()                         # pylibfranka + the no-RT-kernel fallback
            import pylibfranka as plf
            robot = plf.Robot(st.robot_ip, plf.RealtimeConfig.kEnforce if link.realtime_kernel()
                              else plf.RealtimeConfig.kIgnore)
            robot.set_collision_behavior([20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0], [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0],
                                         [20.0, 20.0, 20.0, 25.0, 25.0, 25.0], [20.0, 20.0, 20.0, 25.0, 25.0, 25.0])
            recover_if_needed(robot, self._log)
            reason, progress = self._move_home(robot)
            state = "done" if reason == "done" else "stopped"
            self._update(state=state, progress=progress, message=f"{reason} ({time.time() - t_wall:.0f} s)")
            self._write_log(job, f"{state}: {reason}")
        except Exception as exc:
            why = ""
            try:
                why = errors_text(robot.read_once().last_motion_errors)     # noqa: F821 (robot may not exist)
            except Exception:
                pass
            msg = f"{type(exc).__name__}: {exc}" + (f" | robot: {why}" if why else "")
            self._update(state="error", message=msg)
            self._write_log(job, f"error: {msg}\n{traceback.format_exc()}")

    def _move_home(self, robot) -> tuple[str, float]:
        """Joint move to the home pose (config/robot_home.json): the robot's own joint position controller, a slow
        minimum-jerk path, a smooth stop on the stop button. robot: a connected pylibfranka.Robot.
        Returns (reason, progress 0..1)."""
        import pylibfranka as plf
        from . import home
        from .joint_move import MinJerkPath, check, duration
        robot.set_joint_impedance([3000.0, 3000.0, 3000.0, 2500.0, 2500.0, 2000.0, 2000.0])
        q0 = np.asarray(robot.read_once().q, float)
        target = home.load()
        q1 = home.q_rad(target["q_deg"])
        problems = check(q0, q1, home.LIMITS_DEG)
        if problems:
            raise RuntimeError("Not moving home: " + "; ".join(problems) + ".")
        T = duration(q0, q1)
        path = MinJerkPath(q0, q1, T)
        self._log(f"home pose {np.round(target['q_deg'], 1).tolist()} ({target['source']}), "
                  f"largest joint change {np.degrees(np.max(np.abs(q1 - q0))):.0f}°, {T:.1f} s")
        self._update(message="moving to the home pose", forces=[], force_target=None)
        ctrl = robot.start_joint_position_control(plf.ControllerMode.JointImpedance)
        t = 0.0
        while True:
            state, period = ctrl.readOnce()
            dt = period.to_sec()
            t += dt
            if self._stop.is_set():
                path.stop(t)
            q, finished = path.step(t, dt)
            cmd = plf.JointPositions(q.tolist())
            cmd.motion_finished = finished
            ctrl.writeOnce(cmd)
            if int(t * 1000) % 50 == 0:
                self._update(progress=path.progress, message="moving to the home pose"
                             + (" (stopping)" if path.t_stop is not None else ""))
            if finished:
                break
        return ("done" if path.progress >= 1.0 else "stopped by the user"), path.progress

    def _home_after(self, job, robot, tool, reason) -> str:
        """After a finished erase run: back to the home pose (Erase mode, "Back to home afterwards")."""
        if tool != "eraser" or reason != "done" or not job.settings.extra.get("home_after", True) \
                or self._stop.is_set():
            return reason
        r = getattr(robot, "robot", robot)
        try:
            self._log("erasing done: back to the home pose")
            home_reason, _ = self._move_home(r)
            return reason if home_reason == "done" else f"erased; {home_reason} on the way home"
        except Exception as exc:
            self._log(f"WARNING: could not go home: {type(exc).__name__}: {exc}")
            return f"erased; not moved home ({exc})"

    def _run_pick(self, job: Job):
        """Real robot: pick a tool found by its marker (erasebot/robot/pick.py), or only move the camera above it
        (phase "look"). EE = hand TCP; every move with the robot's Cartesian pose controller."""
        t_wall = time.time()
        robot = None
        try:
            from . import pick as P
            from .gripper_link import expected as grip_expected
            from .pose import recover_if_needed
            from .pose_runner import as_T, run_pose_control
            from .. import calibration
            self.result = None
            st, ex = job.settings, job.settings.extra
            tool, phase = st.tool, ex.get("phase", "pick")
            marker = np.asarray(ex["marker_base"], float)
            self._update(message="connecting to the robot (FCI)")
            link.franka_robot_class()
            import pylibfranka as plf
            robot = plf.Robot(st.robot_ip, plf.RealtimeConfig.kEnforce if link.realtime_kernel()
                              else plf.RealtimeConfig.kIgnore)
            robot.set_collision_behavior([20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0], [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0],
                                         [20.0, 20.0, 20.0, 25.0, 25.0, 25.0], [20.0, 20.0, 20.0, 25.0, 25.0, 25.0])
            robot.set_cartesian_impedance([3000.0, 3000.0, 3000.0, 300.0, 300.0, 300.0])
            robot.set_EE(np.eye(4).reshape(-1, order="F").tolist())          # O_T_EE = the hand TCP
            recover_if_needed(robot, self._log)

            def read_pose():
                return as_T(robot.read_once().O_T_EE_c)

            def run_line(plan, max_force, what):
                self._update(message=what, forces=[])

                def on_status(t, tau, Tm, f_rel, stopping):
                    with self._lock:
                        fh = self._status.forces
                        fh.append((round(t, 3), round(max(f_rel, 0.0), 2)))
                        while fh and fh[0][0] < t - FORCE_HISTORY_S:
                            fh.pop(0)
                    self._update(force_n=max(f_rel, 0.0), message=what + (" (stopping)" if stopping else ""))

                reason, _ = run_pose_control(
                    lambda: robot.start_cartesian_pose_control(plf.ControllerMode.CartesianImpedance),
                    plan, P.UP, max_force, self._stop.is_set, on_status, settle_s=0.3)
                self._log(f"{what}: {reason}")
                return reason

            if phase == "look":
                p, R = P.look_target(marker, read_pose()[:3, :3], calibration.T_hand_camera(), P.LOOK_HEIGHT)
                ok, reason = P.move_to(read_pose, run_line, p, R, "camera above the marker")
                msg = (f"camera {P.LOOK_HEIGHT * 1000:.0f} mm above the {tool} marker: locate it again"
                       if ok else reason)
            else:
                gripper = plf.Gripper(st.robot_ip)
                config = link.core()[0]
                exp = grip_expected(tool)
                force = float(ex.get("grasp_force", config.GRIP_FORCE))

                def gripper_open():
                    gripper.move(0.040, 0.05)

                def gripper_grasp():
                    if exp is None:                       # width not known yet: hold whatever is there
                        gripper.grasp(0.0, 0.02, force, 0.0, 0.080)
                    else:
                        gripper.grasp(exp[0], 0.02, force, exp[1], exp[1])
                    g = gripper.read_once()
                    held = bool(g.is_grasped) and (exp is None or abs(g.width - exp[0]) <= exp[1])
                    return held, float(g.width)

                below = float(ex.get("grasp_below_m", P.GRASP_BELOW_MARKER))
                ok, msg = P.pick(read_pose, run_line, gripper_open, gripper_grasp, P.grasp_point(marker, below),
                                 self._log)
                if ok:
                    self.result = {"held_tool": tool}
            reason = msg
            state = "done" if ok else ("stopped" if "user" in msg else "error")
            self._update(state=state, progress=1.0 if ok else self._status.progress,
                         message=f"{reason} ({time.time() - t_wall:.0f} s)")
            self._write_log(job, f"{state}: {reason}")
        except Exception as exc:
            why = ""
            try:
                from .pose import errors_text
                why = errors_text(robot.read_once().last_motion_errors) if robot is not None else ""
            except Exception:
                pass
            msg = f"{type(exc).__name__}: {exc}" + (f" | robot: {why}" if why else "")
            self._update(state="error", message=msg)
            self._write_log(job, f"error: {msg}\n{traceback.format_exc()}")
        finally:
            _reset_ee(robot)

    def _run_eraser_script(self, job: Job):
        """Real robot: a touch-off with Yash's scripts, run exactly as on the command line (they worked there), with ROS
        sourced for pinocchio: mode "eraser_calib" -> calibration/tcp_calibration_duster.py, "pen_calib" ->
        calibration/tcp_calibration.py. The UI's safety checkbox answers their "Start?" question.
        Output -> job log; Stop -> SIGINT, then SIGTERM; result (its yaml) -> self.result."""
        import shlex
        import signal
        import subprocess
        import yaml
        t_wall = time.time()
        self.result = None
        proc = None
        try:
            st, ex = job.settings, job.settings.extra
            calib_dir = Path(ex.get("calib_dir") or link.IMPEDANCE_DIR.parent / "calibration")    # (tests: a stand-in)
            out = Path(ex["out_file"])
            pen = ex.get("mode") == "pen_calib"
            script, what = ("tcp_calibration.py", "pen") if pen else ("tcp_calibration_duster.py", "eraser")
            args = ["python3", "-u", script, "--ip", st.robot_ip, "--board", str(ex["board_file"])]
            if pen:
                args += ["--pen-length", f"{float(ex['pen_length_m']):.4f}",
                         "--contact-force", f"{float(ex['contact_force_n']):g}",
                         "--stop-force", f"{float(ex['stop_force_n']):g}", "--speed", f"{float(ex['speed_m_s']):.4f}",
                         "--reflex-force", f"{min(30.0, max(10.0, float(ex['stop_force_n']) + 2.0)):g}"]
            else:
                args += ["--pad-offset", f"{float(ex['pad_offset_m']):.4f}", "--offset", f"{float(ex['offset_m']):.4f}",
                         "--below", f"{float(ex['below_m']):.4f}", "--stop-force", f"{float(ex['stop_force_n']):g}"]
            args += ["--out", str(out)]
            self._update(message="resetting the robot's EE to the hand TCP")
            try:                                          # a UI job may have left it at the pen tip / eraser pad
                link.franka_robot_class()
                import pylibfranka as plf
                r = plf.Robot(st.robot_ip, plf.RealtimeConfig.kIgnore)
                r.set_EE(np.eye(4).reshape(-1, order="F").tolist())
                del r
                self._log("robot EE reset to the hand TCP")
            except Exception as exc:
                self._log(f"WARNING: could not reset the robot's EE ({type(exc).__name__}: {exc}); if a UI job ran "
                          "before, the script may see the hand 40-90 mm off")
            if out.exists():
                out.unlink()
            sh = ("for f in /opt/ros/humble/setup.bash $HOME/franka_ros2_ws/install/setup.bash; do "
                  "[ -f \"$f\" ] && source \"$f\" >/dev/null 2>&1; done; exec " + shlex.join(args))
            self._log("$ " + shlex.join(args) + f"   (in {calib_dir})")
            self._update(message=f"starting Yash's {what} calibration ({script})")
            proc = subprocess.Popen(["bash", "-c", sh], cwd=calib_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            proc.stdin.write("y\n")                       # its "Start? The arm will move. [y/N]"
            proc.stdin.flush()

            def watch_stop():
                while proc.poll() is None:
                    if self._stop.is_set():
                        self._log("stop: interrupting the calibration script")
                        os.killpg(proc.pid, signal.SIGINT)
                        try:
                            proc.wait(timeout=2.5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGTERM)
                        return
                    time.sleep(0.05)
            threading.Thread(target=watch_stop, daemon=True).start()
            contacts, last = 0, ""
            for line in proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                last = line.strip()
                self._log(line)
                if "contact at" in line:
                    contacts += 1
                self._update(message=last[:140], progress=min(contacts / 5, 1.0))
            code = proc.wait()
            if code == 0 and out.exists():
                self.result = {f"{what}_calib": yaml.safe_load(out.read_text()), "out_file": str(out)}
                state, msg = "done", f"{what} calibration done: {contacts} contacts, saved {out.name}"
            elif self._stop.is_set():
                state, msg = "stopped", "stopped by the user"
            else:
                state, msg = "error", f"calibration script ended ({code}): {last}"
            self._update(state=state, progress=1.0 if state == "done" else self._status.progress,
                         message=f"{msg} ({time.time() - t_wall:.0f} s)")
            self._write_log(job, f"{state}: {msg}")
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            self._update(state="error", message=f"{type(exc).__name__}: {exc}")
            self._write_log(job, f"error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def _run_touch_pose(self, job: Job):
        """Real robot, touch calibration with the robot's own Cartesian pose controller: straight, stiff moves (our
        soft impedance spring + joint friction made the tool swing and lag on the way). Same TouchPlan, same contact
        detection; it sees the force every tick and cuts each descent at the stop force."""
        t_wall = time.time()
        robot = None
        try:
            from .pose import recover_if_needed
            from .pose_runner import as_T, run_pose_control
            from .touch import TouchPlan
            config = link.core()[0]
            st = job.settings
            tool = st.tool
            board = link.board_for(job.board, "real", tool)
            speed = float(st.extra.get("touch_speed", 0.002))
            if speed > TOUCH_POSE_MAX_SPEED:
                self._log(f"touch speed {speed * 1000:g} mm/s -> {TOUCH_POSE_MAX_SPEED * 1000:g} mm/s (the descent "
                          "starts and stops without a ramp: faster is a jump in the commanded velocity)")
                speed = TOUCH_POSE_MAX_SPEED
            f_stop = float(st.extra.get("touch_stop_n", 3.0))
            self._update(message="connecting to the robot (FCI)")
            self._check_tool(job, tool, False)
            link.franka_robot_class()
            import pylibfranka as plf
            robot = plf.Robot(st.robot_ip, plf.RealtimeConfig.kEnforce if link.realtime_kernel()
                              else plf.RealtimeConfig.kIgnore)
            robot.set_collision_behavior([20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0], [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0],
                                         [20.0, 20.0, 20.0, 25.0, 25.0, 25.0], [20.0, 20.0, 20.0, 25.0, 25.0, 25.0])
            robot.set_cartesian_impedance([3000.0, 3000.0, 3000.0, 300.0, 300.0, 300.0])
            tip = tool_tip(tool, st.extra)
            NE_T_EE = np.eye(4)
            NE_T_EE[2, 3] = tip
            robot.set_EE(NE_T_EE.reshape(-1, order="F").tolist())          # O_T_EE = the tool tip / pad
            recover_if_needed(robot, self._log)
            T0 = as_T(robot.read_once().O_T_EE_c)
            plan = TouchPlan(job.board, board, T0[:3, 3], T0[:3, :3], speed=speed, travel=TOUCH_POSE_TRAVEL, near=TOUCH_POSE_NEAR,
                             f_contact=float(st.extra.get("touch_contact_n", 1.0)), f_stop=f_stop)
            max_force = max(3 * f_stop, TOUCH_DESCENT_STOP_N)
            self.result = None
            self._log(f"touch calibration, {len(plan.targets)} points, {tool} ({tip * 1000:.0f} mm below the hand TCP), "
                      f"POSE control (straight moves, {TOUCH_POSE_TRAVEL * 1000:g} mm/s in the air), descent "
                      f"{speed * 1000:g} mm/s, stop at {f_stop:g} N, safety stop {max_force:g} N above the in-air "
                      f"value during the descents, {TOUCH_MOVE_STOP_N:g} N during the moves")
            self._update(message="moving to the first point", forces=[])

            def on_status(t, tau, Tm, f_rel, stopping):
                k = plan.current_target(tau)
                got = sum(c is not None for c in plan.contacts)
                msg = (f"touching {plan.targets[k][0]} ({got} contacts so far)" if k >= 0
                       else f"moving ({got}/{len(plan.targets)} contacts)") + (" (stopping)" if stopping else "")
                x, y, h = _ui_xyh(job.board, board, Tm[:3, 3])
                with self._lock:
                    fh = self._status.forces
                    fh.append((round(t, 3), round(max(f_rel, 0.0), 2)))
                    while fh and fh[0][0] < t - FORCE_HISTORY_S:
                        fh.pop(0)
                self._update(progress=min(tau / plan.duration, 1.0), tool_xy_mm=(x, y), tool_down=h < 0.001,
                             force_n=max(f_rel, 0.0), message=msg)

            reason, _ = run_pose_control(
                lambda: robot.start_cartesian_pose_control(plf.ControllerMode.CartesianImpedance),
                plan, board.normal, max_force, self._stop.is_set, on_status, settle_s=0.3,
                observe=plan.observe, finished=lambda: plan.done_at is not None, force_check=lambda tau, f: plan.safety(tau, f, max_force, TOUCH_MOVE_STOP_N))
            self.result = plan.result()
            got = sum(c is not None for c in plan.contacts)
            for name, h, fm in zip(*[plan.result().names, plan.result().heights_mm, plan.fmax]):
                self._log(f"{name}: " + ("no contact" if h is None else f"{h:+.2f} mm") + f", max {fm:.1f} N")
            state = "done" if reason == "done" else ("stopped" if "user" in reason else "error")
            self._update(state=state, progress=1.0 if state == "done" else self._status.progress, tool_down=False,
                         message=f"{reason}, {got}/{len(plan.targets)} contacts ({time.time() - t_wall:.0f} s)")
            self._write_log(job, f"{state}: {reason}")
        except Exception as exc:
            why = ""
            try:
                from .pose import errors_text
                why = errors_text(robot.read_once().last_motion_errors) if robot is not None else ""
            except Exception:
                pass
            msg = f"{type(exc).__name__}: {exc}" + (f" | robot: {why}" if why else "")
            self._update(state="error", tool_down=False, message=msg)
            self._write_log(job, f"error: {msg}\n{traceback.format_exc()}")
        finally:
            _reset_ee(robot)

    def _run_position(self, job: Job):
        """Real robot, position control like DrawBot: the robot's own Cartesian pose controller follows the plan,
        the tool goes `press depth` into the board, no push force (erasebot/robot/pose_runner.py)."""
        t_wall = time.time()
        robot = None
        try:
            from types import SimpleNamespace
            from .pose import errors_text, recover_if_needed
            from .pose_runner import as_T, run_pose_control
            config = link.core()[0]
            st = job.settings
            dry = bool(st.extra.get("dry_run"))
            strokes = job.strokes.strokes
            tool = "eraser" if any(s.tool == "eraser" for s in strokes) else "pen"
            board = link.board_for(job.board, "real", tool)
            press = float(st.extra.get("press_mm", 1.0)) / 1000
            max_force = float(st.extra.get("position_max_force", POSITION_MAX_FORCE))
            scale = float(st.extra.get("real_speed_scale", 1.0))
            ms = MotionSettings(push_n=0.0, speed=st.speed_mm_s / 1000 * scale,
                                travel=min(st.travel_mm_s / 1000 * scale, REAL_TRAVEL_MAX),
                                lift=st.lift_mm / 1000, entry=config.ENTRY_HEIGHT, depth=0.0 if dry else press,
                                hover=float(st.extra.get("dry_height", 0.05)) if dry else 0.0)
            _corners(ms, st.extra)
            ms.vertical *= scale
            if tool == "eraser":
                _eraser_descent(ms)
                _need_eraser_plane(job, dry)
            self._update(message="connecting to the robot (FCI)")
            self._check_tool(job, tool, dry)
            link.franka_robot_class()                     # pylibfranka + the no-RT-kernel fallback
            import pylibfranka as plf
            robot = plf.Robot(st.robot_ip, plf.RealtimeConfig.kEnforce if link.realtime_kernel()
                              else plf.RealtimeConfig.kIgnore)
            # reflex thresholds above the force stop: the stop slows the path down smoothly first, the reflex is the
            # backup (with the defaults' 20 N the reflex fired together with a 20 N force stop)
            robot.set_collision_behavior(POSITION_REFLEX_JOINT_NM, POSITION_REFLEX_JOINT_NM,
                                         POSITION_REFLEX_CART, POSITION_REFLEX_CART)
            # Franka's internal Cartesian stiffness for the pose controller: 3000 N/m (as move_x.py), so pressing the
            # tool 1 mm into a rigid board costs at most ~3 N even without the pen holder's spring
            robot.set_cartesian_impedance([3000.0, 3000.0, 3000.0, 300.0, 300.0, 300.0])
            tip = tool_tip(tool, st.extra)
            NE_T_EE = np.eye(4)
            NE_T_EE[2, 3] = tip
            robot.set_EE(NE_T_EE.reshape(-1, order="F").tolist())     # O_T_EE = the tool tip
            recover_if_needed(robot, self._log)
            T0 = as_T(robot.read_once().O_T_EE_c)                       # start exactly at the commanded pose
            s0 = SimpleNamespace(ee_pos=T0[:3, 3].copy(), ee_rot=T0[:3, :3].copy())
            self._update(message="checking and planning the path")
            _preflight(board, s0, job, strokes, ms, config)
            plan = strokes_plan(job.board, board, strokes, s0.ee_pos, s0.ee_rot, ms)
            settle = float(st.extra.get("real_settle_s", 1.5))
            self._log(f"POSITION control (robot's Cartesian pose controller): {len(strokes)} strokes, "
                      + (f"DRY RUN {ms.hover * 1000:.0f} mm above the board" if dry else
                         f"press {press * 1000:g} mm into the board, no push force")
                      + f", tool tip {tip * 1000:.0f} mm below the TCP, force stop {max_force:g} N, "
                        f"plan {plan.duration:.1f} s")
            self._update(message="moving to the start", forces=[], force_stop=max_force, force_target=None)
            limiter = None

            def on_status(t, tau, Tm, f_rel, stopping):
                x, y, h = _ui_xyh(job.board, board, Tm[:3, 3])
                k = plan.stroke_at(tau)
                msg = ("stopping" if stopping else "moving to the start" if k < 0 and tau < plan.duration / 2
                       else "moving away from the board" if k < 0 else
                       f"stroke {k + 1}/{len(strokes)}" + (" (dry run)" if dry else ""))
                if limiter is not None and limiter.f_air is not None and limiter.f_filt is not None:
                    f_rel = limiter.f_filt - limiter.f_air     # against the in-air value learnt above the board
                with self._lock:
                    fh = self._status.forces
                    fh.append((round(t, 3), round(max(f_rel, 0.0), 2)))
                    while fh and fh[0][0] < t - FORCE_HISTORY_S:
                        fh.pop(0)
                self._update(progress=min(tau / plan.duration, 1.0), tool_xy_mm=(x, y), tool_down=h < 0.001,
                             force_n=max(f_rel, 0.0), stroke_index=max(k, 0) + 1, message=msg)

            if tool == "eraser":
                if job.board.T_base_drawing_eraser is not None:
                    off = float(np.asarray(job.board.T_base_drawing_eraser)[:3, 3] @ board.normal
                                - np.asarray(job.board.T_base_drawing)[:3, 3] @ board.normal) * 1000
                    self._log(f"erasing on the eraser's touched plane ({off:+.1f} mm against the drawing plane)")
                else:
                    self._log("WARNING: no eraser plane: erasing on the DRAWING plane (camera / pen). The eraser may "
                              "meet the board much earlier (Yash's eraser plane was 14.5 mm above the camera "
                              "plane): touch-calibrate the eraser (Board -> Touch calibration -> Eraser).")
            limiter = None
            if not dry:                                   # force control for both tools
                from .pose_runner import ContactForceLimiter
                f_set = float(st.force_n) if st.force_n else (ERASER_FORCE if tool == "eraser" else PEN_FORCE)
                if f_set >= max_force - 2.0:
                    f_set = max_force - 2.0
                    self._log(f"{tool} force set to {f_set:g} N (2 N below the force stop {max_force:g} N)")
                limiter = ContactForceLimiter(board.height, board.normal, f_set)
                self._update(force_target=f_set)
                where = "Erase mode -> Force" if tool == "eraser" else "Robot mode -> Pen force"
                self._log(f"{tool} force {f_set:g} N ({where}): in contact the {tool} is pressed deeper "
                          f"(up to {limiter.max_down * 1000:.0f} mm) or lifted (up to {limiter.max_up * 1000:.0f} mm) "
                          "to press with it")
            reason, log = run_pose_control(
                lambda: robot.start_cartesian_pose_control(plf.ControllerMode.CartesianImpedance),
                plan, board.normal, max_force, self._stop.is_set, on_status, settle, limiter=limiter)
            if limiter is not None:
                self._log(f"force control: mean force in contact {limiter.wipe_force_mean:.1f} N (set "
                          f"{limiter.target:g} N); {tool} pressed up to {-limiter.z_min * 1000:.1f} mm deeper and "
                          f"lifted up to {limiter.z_max * 1000:.1f} mm against the plan")
                if limiter.z_max >= limiter.max_up - 1e-4 or -limiter.z_min >= limiter.max_down - 1e-4:
                    self._log(f"WARNING: the force control used all of its range: the {tool} plane is far off the "
                              f"board. Calibrate the {tool} again (Board -> Touch calibration -> {tool.capitalize()}).")
            if len(log["t"]):
                err = np.linalg.norm(log["pos"] - log["target"], axis=1) * 1000
                self._log(f"duration {log['t'][-1]:.1f} s | tracking error mean {err.mean():.1f} mm, max {err.max():.1f} mm"
                          f" | peak force {max(log['f'].max(), 0.0):.1f} N")
                if len(log["t"]) > 20:
                    self._log(tremble_text({"t": log["t"], "pos": log["pos"]}, board.normal))
            if reason == "done":
                reason = self._home_after(job, robot, tool, reason)
            state = "done" if reason == "done" or reason.startswith("erased") else \
                ("stopped" if "user" in reason else "error")
            self._update(state=state, progress=1.0 if state == "done" else self._status.progress, tool_down=False,
                         message=f"{reason} ({time.time() - t_wall:.0f} s)")
            self._write_log(job, f"{state}: {reason}")
        except Exception as exc:
            why = ""
            try:
                from .pose import errors_text
                why = errors_text(robot.read_once().last_motion_errors) if robot is not None else ""
            except Exception:
                pass
            msg = f"{type(exc).__name__}: {exc}" + (f" | robot: {why}" if why else "")
            self._update(state="error", tool_down=False, message=msg)
            self._write_log(job, f"error: {msg}\n{traceback.format_exc()}")
        finally:
            _reset_ee(robot)

    def _check_tool(self, job, tool, dry):
        """No check: the user confirms the tool is in the gripper (the safety checkbox). The gripper's own
        "grasped" flag was unreliable (a tool put in by hand, or after a grasp at another width, reads False)."""
        if not dry:
            self._log(f"tool: {tool} (confirmed by the user, not checked)")

    def _write_log(self, job, text):
        """Every job's outcome (and the traceback of an error) in logs/robot_runs.log, for later diagnosis."""
        try:
            RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(RUN_LOG, "a") as f:
                f.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {self.backend} '{job.name}'\n")
                for line in self.status().log:
                    f.write(f"  {line}\n")
                f.write(text.rstrip() + "\n")
        except OSError:
            pass

    def _robot(self, job, tool, board, config, dry=False):
        if self.backend == "sim":                 # the simulated arm starts at the home pose
            from . import home
            robot = link.sim_robot_class()(board, q0=home.q_rad(home.load()["q_deg"]))
            k = float(job.settings.extra.get("sim_friction", 1.0))
            if k != 1.0:                          # joint friction (MuJoCo frictionloss) x k, to resemble the FR3
                robot.model.dof_frictionloss[:7] *= k
                self._log(f"simulation joint friction x{k:g}: "
                          + ", ".join(f"{v:.2f}" for v in robot.model.dof_frictionloss[:7]) + " Nm")
            return robot
        FrankaRobot = link.franka_robot_class()
        self._check_tool(job, tool, dry)
        robot = FrankaRobot(job.settings.robot_ip)
        from .pose import recover_if_needed
        recover_if_needed(robot.robot, self._log)
        tip = tool_tip(tool, job.settings.extra)  # his FrankaRobot sets the CAD duster pad as EE: the real tool's
        T = np.eye(4)
        T[2, 3] = tip
        robot.robot.set_EE(np.asarray(T, float).reshape(-1, order="F").tolist())
        self._log(f"{tool} tip {tip * 1000:.0f} mm below the hand TCP")
        return robot


def tremble(log, normal, window_s=0.05) -> tuple[float, float]:
    """How much the tool jitters: RMS of the tool speed after removing its slow part (a 50 ms moving average),
    along the board normal and in the board plane, in mm/s. Smooth motion: ~0; stick-slip / chatter: several mm/s."""
    t, p = np.asarray(log["t"]), np.asarray(log["pos"])
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.001
    v = np.diff(p, axis=0) / dt
    n = max(3, int(window_s / dt))
    smooth = np.vstack([np.convolve(v[:, k], np.ones(n) / n, mode="same") for k in range(3)]).T
    fast = (v - smooth)[n:-n] if len(v) > 2 * n else v - smooth
    along = fast @ np.asarray(normal, float)
    inplane = fast - np.outer(along, normal)
    return float(np.sqrt(np.mean(along ** 2)) * 1000), float(np.sqrt(np.mean(np.sum(inplane ** 2, axis=1))) * 1000)


def tremble_text(log, normal) -> str:
    a, b = tremble(log, normal)
    verdict = "smooth" if max(a, b) < 2 else "some trembling" if max(a, b) < 8 else "TREMBLING"
    return f"tremble (fast speed changes): {a:.1f} mm/s along the normal, {b:.1f} mm/s in the plane -> {verdict}"


def state_is_error(reason: str) -> bool:
    return reason.startswith("ERROR") or reason.startswith("SAFETY")


def _preflight(board, s0, job, strokes, ms, config):
    """Before anything moves on the real robot (as Pranav's run_real.py): refuse with a clear reason."""
    from .plans import _rot_error
    problems = []
    h0 = board.height(s0.ee_pos)
    if h0 < 0.03:
        problems.append(f"the tool point is {h0 * 1000:.0f} mm above the board: guide the arm up to at least 30 mm")
    # (no limit on how far away the first point is: the home pose is high above the board so the camera sees all
    # markers, and the first move is a slow minimum-jerk line; Pranav's 60 cm limit was for his soft spring)
    tilt = float(np.degrees(np.linalg.norm(_rot_error(board.tool_rotation(s0.ee_rot), s0.ee_rot))))
    if tilt > 45:
        problems.append(f"the hand is {tilt:.0f}° from pointing at the board: turn it roughly downwards (< 45°)")
    if problems:
        raise RuntimeError("Not started: " + "; ".join(problems) + ".")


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
    """Offscreen MuJoCo render of the sim in its own thread, looking at the board from the far side.

    The sim only hands over its joint angles (cheap); the view thread copies them into its own MjData and renders,
    so rendering never slows the control loop down.
    """

    def __init__(self, robot, board, geometry, fps: float = VIEW_FPS):
        import mujoco
        self._mj, self._model = mujoco, robot.model
        self._data = mujoco.MjData(robot.model)
        self._q = None
        self._image: bytes | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._every = 1.0 / max(1.0, fps)
        cam = mujoco.MjvCamera()
        u, v = geometry.to_drawing(geometry.width_mm / 2, geometry.height_mm / 2)
        centre = board.to_base(float(u), float(v), 0.0)
        away = centre[:2] / (np.linalg.norm(centre[:2]) or 1.0)
        cam.lookat[:] = (centre + np.r_[-away * 0.15, 0.10])           # between the board and the robot
        cam.distance = 1.5
        # azimuth = viewing direction: from beyond the board back towards the robot, a little from the side
        cam.azimuth = float(np.degrees(np.arctan2(-away[1], -away[0]))) + 30.0
        cam.elevation = -35.0
        self._cam = cam
        self.update(robot.data.qpos)
        self._thread = threading.Thread(target=self._loop, name="sim-view", daemon=True)
        self._thread.start()

    def update(self, qpos):
        with self._lock:
            self._q = np.array(qpos, float)

    def image(self) -> bytes | None:
        with self._lock:
            return self._image

    def _loop(self):
        import cv2
        mj = self._mj
        try:
            vis = self._model.vis.global_                  # the offscreen buffer must fit the image
            vis.offheight, vis.offwidth = max(vis.offheight, VIEW_SIZE[0]), max(vis.offwidth, VIEW_SIZE[1])
            renderer = mj.Renderer(self._model, *VIEW_SIZE)
        except Exception:                                  # no OpenGL here: no view
            return
        try:
            while True:
                t0 = time.perf_counter()
                with self._lock:
                    q = self._q
                if q is not None:
                    self._data.qpos[:] = q
                    mj.mj_kinematics(self._model, self._data)
                    renderer.update_scene(self._data, camera=self._cam)
                    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR),
                                           [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        with self._lock:
                            self._image = buf.tobytes()
                if self._stop.is_set():                    # one last image after the stop request
                    break
                self._stop.wait(max(0.0, self._every - (time.perf_counter() - t0)))
        finally:
            try:
                renderer.close()
            except Exception:
                pass

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
