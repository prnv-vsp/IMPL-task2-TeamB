"""Robot mode: FR3 connection, which simulator Simulate uses, pen motion settings, camera, setup file, job."""
from __future__ import annotations

import json
import time

from .. import services
from . import state, widgets


def _check(ss):
    """Read-only: libraries, this PC's real-time setup and governor, the robot's mode (Reflex + why), the gripper."""
    from ..robot import system
    from ..robot.pose import MONITOR, connect, errors_text, mode_name
    lines, problems = [], []
    try:
        services.runner("real", state.board(ss))
    except services.NotAvailable as exc:
        ss.msg = ("warning", str(exc))
        return
    facts, warnings = system.report()
    lines.append("PC: " + ", ".join(facts))
    problems += warnings
    if services.busy() == "real":
        ss.msg = ("info", "A job runs on the robot. " + " ".join(lines))
        return
    was = MONITOR.running
    MONITOR.stop()                                       # one FCI client at a time
    try:
        robot, gripper = connect(ss.robot_ip)
        s = robot.read_once()
        mode = mode_name(s)
        lines.append(f"robot {ss.robot_ip}: mode {mode}")
        if mode == "Reflex":
            problems.append(f"Robot in Reflex: {errors_text(s.last_motion_errors) or 'no reason given'} "
                            "(a job recovers it first, or click Recover robot).")
        q4 = float(s.q[3]) * 57.2958
        if q4 > -30:
            problems.append(f"Elbow nearly straight (joint 4 at {q4:.0f}°): Cartesian moves may refuse to start "
                            "(singular pose). Bend the elbow.")
        if gripper is not None:
            g = gripper.read_once()
            lines.append(f"gripper {g.width * 1000:.1f} mm, grasped {g.is_grasped}")
        del robot
    except Exception as exc:
        problems.append(f"Robot not reachable: {exc}. FCI on (Desk: Execution, Activate FCI), cable in C2?")
    if was:
        MONITOR.start(ss.robot_ip)
    text = "  \n".join(lines + [f"⚠ {p}" for p in problems])
    ss.msg = ("warning" if problems else "success", text)


def _load_setup(ss):
    up = ss.get("setup_upload")
    if up is None:
        return
    try:
        data = json.loads(up.getvalue())
        values = data.get("settings", data)
        if not isinstance(values, dict):
            raise ValueError("no settings in the file")
    except (ValueError, json.JSONDecodeError) as exc:
        ss.msg = ("error", f"Could not read {up.name}: {exc}")
        return
    loaded = [k for k in state.SETUP_FIELDS if k in values]
    for k in loaded:
        ss[k] = values[k]
    for change in state.raise_old_defaults(ss):
        state.log(ss, f"Setup: old default raised: {change}")
    extra = []
    try:
        extra = _restore_files(data)
    except Exception as exc:
        ss.msg = ("warning", f"Settings loaded, but {exc}")
        return
    state.log(ss, f"Setup loaded from {up.name} ({len(loaded)} settings{', ' + ', '.join(extra) if extra else ''})")
    ss.msg = ("success", f"Loaded {len(loaded)} settings from {up.name}" + (f", plus {' and '.join(extra)}." if extra
                                                                            else "."))


def _setup_files() -> dict:
    """The config files that belong to a setup: home pose and board calibration (as saved in config/)."""
    from .. import calibration
    from ..robot import home
    out = {"home_pose": home.load()}
    if calibration.CONFIG.exists():
        out["board_calibration_yaml"] = calibration.CONFIG.read_text()
    return out


def _restore_files(data) -> list[str]:
    from .. import calibration
    from ..board import BoardGeometry
    from ..robot import home
    done = []
    if isinstance(data.get("home_pose"), dict) and "q_deg" in data["home_pose"]:
        home.save(data["home_pose"]["q_deg"], data["home_pose"].get("source") or "setup file")
        done.append("the home pose")
    text = data.get("board_calibration_yaml")
    if text:
        BoardGeometry.from_calibration(text)                 # refuse a broken file before writing it
        calibration.CONFIG.parent.mkdir(parents=True, exist_ok=True)
        calibration.CONFIG.write_text(text)
        done.append("the board calibration")
    return done


def page(st):
    ss = st.session_state
    with st.sidebar:
        st.subheader("Robot")
        st.text_input("FR3 IP", key="robot_ip", help="Desk: FCI on, brakes open, Franka Hand set as end effector.")
        st.button("Check connection", on_click=_check, args=(ss,), width="stretch")
        st.toggle("Dry run (no contact)", key="dry_run",
                  help="Drawing and erasing drive the whole path this high above the board: nothing is touched, "
                       "no tool needed. For trying a trajectory on the real robot first.")
        st.number_input("Dry run height (mm)", 20.0, 200.0, step=10.0, key="dry_height_mm", disabled=not ss.dry_run)
        st.radio("Control mode", ["impedance", "position"], key="control_mode",
                 format_func={"impedance": "Impedance (force)", "position": "Position (like DrawBot)"}.get,
                 help="Impedance: our 1 kHz loop pulls the tool to the path with a spring and pushes with the set "
                      "force. Position: the robot's own Cartesian pose controller follows the path stiffly (no lag, "
                      "no stick-slip), the tool goes the press depth into the board and the pen spring makes the "
                      "force, as in the drawing assignment. The touch calibration on the robot always uses the robot's pose "
                      "controller (straight moves).")
        if ss.control_mode == "position":
            c1, c2 = st.columns(2)
            c1.number_input("Press depth (mm)", 0.0, 5.0, step=0.5, key="press_mm",
                            help="How far the tool goes into the board while drawing / erasing. The pen holder "
                                 "spring turns this into the contact force (DrawBot: 0 to 1 mm).")
            c2.number_input("Force stop (N)", 3.0, 28.0, step=1.0, key="position_max_force",
                            help="Emergency stop: above this force along the board normal the path slows down to a "
                                 "stop and the job ends.")
            st.number_input("Eraser force limit (N)", 2.0, 18.0, step=1.0, key="eraser_force_limit",
                            help="Erasing: while pressing, the pad is lifted (up to 15 mm) as far as needed to press "
                                 "no harder than this, where the board is higher than the calibrated plane. Never "
                                 "deeper than planned. Keep it below the force stop.")
            c1, c2 = st.columns(2)
            c1.radio("Corners", ["smooth", "stop"], key="position_corners",
                     format_func={"smooth": "Smooth", "stop": "Stop at every point"}.get,
                     help="The robot's pose controller rejects a jump in the velocity. Smooth: each corner is "
                          "rounded and the speed drops only as much as the curve needs (no stop, no jump). Stop at "
                          "every point: each segment starts and ends at rest (DrawBot style, slow).")
            c2.number_input("Corner cut (mm)", 0.1, 3.0, step=0.1, key="corner_cut_mm",
                            disabled=ss.position_corners != "smooth",
                            help="How far a rounded corner may pass from the corner point. 0.8 mm: a 90 deg "
                                 "corner gets a ~2 mm radius (below the pen's line width). Larger = faster corners.")
        with st.expander("Real robot controller"):
            st.caption("Defaults = tested on the FR3 (2026-11-23): stiffness x0.5, rotation x0.5, no integral, "
                       "full speed, hold 1.5 s at the end.")
            st.slider("Stiffness scale", 0.2, 1.5, step=0.1, key="real_gain_scale",
                      help="x K_TRANS (800/800/400 N/m). Lower: the arm hangs further behind its target.")
            st.slider("Rotation stiffness scale", 0.2, 1.5, step=0.1, key="real_rot_gain_scale",
                      help="x K_ROT (150 Nm/rad): keeps the tool pointing at the board.")
            st.select_slider("Integral gain", [0.0, 500.0, 1000.0, 1500.0, 2000.0], key="real_ki",
                             help="Pulls out the friction offset over time (sim: 1500 -> 1.5 mm mean error). "
                                  "0 on the real robot until tested.")
            st.slider("Speed scale", 0.1, 1.0, step=0.1, key="real_speed_scale")
            st.number_input("Hold at the end (s)", 0.5, 5.0, step=0.5, key="real_settle_s",
                            help="Hold the last point this long before finishing: with 0.5 s the run ended while "
                                 "the arm was still moving.")
            st.button("Back to the tested values", on_click=_controller_defaults, args=(ss,), width="stretch")
        st.subheader("Simulate")
        st.radio("Simulate buttons run in", [k for k in services.BACKENDS if k != "real"], key="sim_backend",
                 format_func=services.BACKENDS.get, disabled=services.busy() is not None,
                 help="MuJoCo: Pranav's control loop with physics. UI demo: plays the path back in the app only, "
                      "for trying the UI without the simulator.")
        st.select_slider("Simulation speed", options=[1.0, 2.0, 4.0, 0.0], key="sim_speed",
                         format_func=lambda v: "as fast as possible" if v == 0 else f"{v:g}× real time",
                         help="MuJoCo only. 1× shows the real cycle time.")
        st.radio("Show the simulation", ["app", "window", "both"], key="sim_display", horizontal=True,
                 format_func={"app": "In the app", "window": "MuJoCo window", "both": "Both"}.get,
                 help="In the app: an image in the run panel. MuJoCo window: MuJoCo's own 3D window, smooth, "
                      "turn and zoom with the mouse; closing it stops the job.")
        st.toggle("Simulate with the real-robot controller", key="sim_use_real_controller",
                  help="On: the simulation uses the stiffness, rotation, integral, speed and hold settings of "
                       "'Real robot controller' below, so you can tune them in the sim first. Off: the sim's own "
                       "defaults (stiffness x1, integral 1500).")
        st.slider("Sim joint friction ×", 0.5, 4.0, step=0.25, key="sim_friction",
                  help="Scales the MuJoCo model's joint friction (~1.1 Nm on joints 1-4). The real FR3 has more "
                       "friction: raise it until the sim trembles like the robot, then tune the gains.")
        st.slider("3D view in the app (frames per second)", 2, 15, key="sim_fps",
                  disabled=ss.sim_display == "window",
                  help="Above ~15 the page itself becomes the limit; use the MuJoCo window for smooth motion.")
        st.subheader("Camera")
        st.selectbox("Camera", list(services.CAMERAS), key="camera_source", format_func=services.CAMERAS.get,
                     help="Auto uses the D435 when it is plugged in and free, else the simulated camera.")
        st.slider("Live view (frames per second)", 1, 15, key="cam_fps",
                  help="How often the live camera views refresh. The camera itself runs at 30 fps; "
                       "more than ~10 makes the page busy.")
        st.subheader("Setup file")
        settings = {k: ss.get(k) for k in state.SETUP_FIELDS}
        st.download_button("Save setup", json.dumps({"erasebot_setup": 1, "settings": settings, **_setup_files()},
                                                    indent=2),
                           file_name=time.strftime("erasebot-setup-%Y%m%d-%H%M.json"), mime="application/json",
                           width="stretch", help="Every setting of all modes, the home pose and the board "
                                                 "calibration, in one file.")
        st.file_uploader("Load setup", type=["json"], key="setup_upload", on_change=_load_setup, args=(ss,))

    state.message(st)
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("**Drawing with the pen**")
        c1, c2 = st.columns(2)
        c1.number_input("Pen force (N)", 0.5, 15.0, step=0.5, key="pen_force",
                        help="Push along the board normal while drawing (impedance control).")
        c2.number_input("Drawing speed (mm/s)", 5.0, 200.0, step=5.0, key="pen_speed")
        c1.number_input("Travel speed (mm/s)", 20.0, 400.0, step=10.0, key="travel_speed",
                        help="Tool up, between strokes. Also used when erasing.")
        c2.number_input("Lift (mm)", 5.0, 100.0, step=1.0, key="lift_mm", help="Tool height between strokes.")
    with right, st.container(border=True):
        st.markdown("**Safety**")
        st.caption("The control loop stops cleanly on: force along the normal > 25 N, tool below the board, "
                   "tool near the board outside the area, speed > 0.5 m/s, tracking error > 10 cm, tilt > 15°. "
                   "Keep a hand on the external stop on the real robot.")
    _pose_card(st)
    _home_card(st)
    _relative_square_card(st)
    widgets.run_panel(st)
    _run_log(st)
    with st.expander("App log (this browser)", expanded=False):
        st.code("\n".join(ss.log[:200]) or "Nothing yet.", language=None)


def _run_log(st):
    """logs/robot_runs.log: every robot / simulation job with its settings, timing, result and errors."""
    from ..robot.runner import RUN_LOG
    with st.expander(f"Robot run log ({RUN_LOG.parent.name}/{RUN_LOG.name})", expanded=True):
        if not RUN_LOG.exists():
            st.caption("No jobs yet.")
            return
        text = RUN_LOG.read_text(errors="replace")
        blocks = text.split("=== ")[1:]
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        n = c1.select_slider("Show the last jobs", [1, 3, 5, 10, 20], value=3, key="runlog_n")
        c2.download_button("Download all", text, file_name="robot_runs.log", width="stretch")
        shown = "".join("=== " + b for b in blocks[-n:])
        st.code(shown or "No jobs yet.", language=None)


# ---------- live robot pose (read only) ----------
def _pose_start(ss):
    from ..robot.pose import MONITOR
    if services.busy() == "real":
        ss.msg = ("warning", "A job runs on the robot: the pose is shown in the job panel.")
        return
    MONITOR.start(ss.robot_ip)


def _pose_stop(ss):
    from ..robot.pose import MONITOR
    MONITOR.stop()


def _relative_square(ss):
    from ..contracts import JobSettings
    from ..drawing.strokes import StrokeList
    from . import widgets
    b = state.board(ss)
    settings = JobSettings(backend="real", robot_ip=ss.robot_ip,
                           extra={"mode": "relative_square", "size_m": float(ss.rel_square_mm) / 1000,
                                  "speed_m_s": float(ss.rel_square_speed) / 1000, **state.real_controller(ss)})
    widgets.start_job(ss, StrokeList(b.width_mm, b.height_mm, None, []), settings, "Test square (no board)")


def _relative_square_card(st):
    ss = st.session_state
    with st.container(border=True):
        st.markdown("**Test square (no board)** · Yash's run_square --relative")
        st.caption("The hand draws a square in the air at its CURRENT height and orientation, starting where it is: "
                   "first +x (away from the robot base), then +y. No board, no calibration, nothing touched. "
                   "Uses the controller settings above.")
        c1, c2, c3 = st.columns([1, 1, 1.4], vertical_alignment="bottom")
        c1.number_input("Side (mm)", 20.0, 300.0, step=10.0, key="rel_square_mm")
        c2.number_input("Speed (mm/s)", 10.0, 200.0, step=10.0, key="rel_square_speed")
        with c3:
            st.checkbox("Space clear in +x / +y, hand on the stop", key="safe_relative")
            st.button("Run test square on the robot", type="primary", on_click=_relative_square, args=(ss,),
                      width="stretch", disabled=not ss.get("safe_relative"))


def _controller_defaults(ss):
    from . import state as st_
    for k in ("real_gain_scale", "real_rot_gain_scale", "real_ki", "real_speed_scale", "real_settle_s"):
        ss[k] = st_.DEFAULTS[k]


def _recover(ss):
    from ..robot.pose import MONITOR, connect, mode_name, recover_if_needed
    if services.busy() == "real":
        ss.msg = ("warning", "A job runs on the robot.")
        return
    was = MONITOR.running
    MONITOR.stop()                                       # one FCI client at a time
    lines = []
    try:
        robot, _ = connect(ss.robot_ip)
        if not recover_if_needed(robot, lines.append):
            lines.append(f"Nothing to recover: robot mode {mode_name(robot.read_once())}.")
        del robot
        ss.msg = ("success", " ".join(lines))
    except Exception as exc:
        ss.msg = ("error", f"Recovery failed: {exc}. Use Desk.")
    if was:
        MONITOR.start(ss.robot_ip)


def _pose_card(st):
    ss = st.session_state
    from ..robot.pose import MONITOR
    with st.container(border=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.markdown("**Robot pose** · read only, the robot does not move")
        st.button("Recover robot (after a reflex)", on_click=_recover, args=(ss,), key="recover",
                  help="If a safety reflex stopped the robot (mode 'Reflex'), show why and acknowledge it. "
                       "Jobs do this by themselves before they start. The robot does not move.")
        if MONITOR.running:
            c2.button("Stop", on_click=_pose_stop, args=(ss,), width="stretch", key="pose_stop")
        else:
            c2.button("Show live", on_click=_pose_start, args=(ss,), width="stretch", key="pose_start",
                      help="Needs FCI activated in Desk. Uses the FCI connection: stops itself before a robot job.")

        @st.fragment(run_every=0.3 if MONITOR.running else None)
        def live():
            if MONITOR.error:
                st.error(f"{MONITOR.error}  \nIs FCI activated in Desk, and the IP right?")
                return
            p = MONITOR.pose
            if p is None:
                st.caption("Connecting..." if MONITOR.running else "Not connected.")
                return
            if p.mode == "Reflex" or p.errors:
                st.error(f"Robot mode {p.mode}" + (f": {p.errors}" if p.errors else "")
                         + " — click Recover robot (or start a job: it recovers first).")
            cols = st.columns(3)
            cols[0].metric("x / y / z (m)", " / ".join(f"{v:.3f}" for v in p.position))
            cols[1].metric("roll / pitch / yaw (°)", " / ".join(f"{v:.0f}" for v in p.rpy_deg))
            cols[2].metric("Tool from straight down", f"{p.tool_down_deg:.0f}°")
            st.caption("Joints (°): " + ", ".join(f"{v:.1f}" for v in p.q_deg)
                       + f" · external force (N): {', '.join(f'{v:.1f}' for v in p.f_ext)} · mode {p.mode}"
                       + (f" · gripper {p.gripper_mm:.1f} mm" if p.gripper_mm is not None else ""))
        live()


# ---------- home pose (config/robot_home.json) ----------
def _home_text(q):
    return ", ".join(f"{v:g}" for v in q)


def _home_save_typed(ss):
    from ..robot import home
    try:
        data = home.save(home.parse(ss.home_text), "typed in the UI")
    except ValueError as exc:
        ss.msg = ("error", str(exc))
        return
    state.log(ss, "Home pose saved (typed)")
    ss.msg = ("success", "Home pose saved to config/robot_home.json.")
    ss.home_text = _home_text(data["q_deg"])


def _home_from_robot(ss):
    from ..robot import home
    from ..robot.pose import MONITOR, connect, to_pose
    try:
        if MONITOR.running and MONITOR.pose is not None and MONITOR.ip == ss.robot_ip:
            pose = MONITOR.pose
        else:
            if services.busy() == "real":
                raise RuntimeError("A job runs on the robot.")
            robot, _ = connect(ss.robot_ip)
            pose = to_pose(robot.read_once())
        data = home.save(pose.q_deg, f"robot pose at {ss.robot_ip}")
    except Exception as exc:
        ss.msg = ("error", f"Could not take the robot pose: {exc}. Is FCI activated in Desk?")
        return
    ss.home_text = _home_text(data["q_deg"])
    state.log(ss, "Home pose saved from the robot")
    ss.msg = ("success", "The robot's current pose is the new home pose (config/robot_home.json).")


def _go_home(ss):
    from ..contracts import JobSettings
    from ..drawing.strokes import StrokeList
    from . import widgets
    b = state.board(ss)
    widgets.start_job(ss, StrokeList(b.width_mm, b.height_mm, None, []),
                      JobSettings(backend="real", robot_ip=ss.robot_ip, extra={"mode": "home"}), "Go to home pose")


def _home_reset(ss):
    from ..robot import home
    data = home.save(home.DEFAULT_DEG, "Franka ready pose (reset)")
    ss.home_text = _home_text(data["q_deg"])
    ss.msg = ("success", "Home pose reset to Franka's ready pose.")


def _home_card(st):
    ss = st.session_state
    from ..robot import home
    data = home.load()
    ss.setdefault("home_text", _home_text(data["q_deg"]))
    with st.container(border=True):
        st.markdown("**Home pose** · jobs start from and end here")
        st.text_input("Joint angles 1 to 7 (degrees)", key="home_text",
                      help="Saved in erasebot/config/robot_home.json, shared through git.")
        c1, c2, c3 = st.columns(3)
        c1.button("Save these angles", on_click=_home_save_typed, args=(ss,), width="stretch")
        c2.button("Use the robot's current pose", on_click=_home_from_robot, args=(ss,), type="primary",
                  width="stretch", help="Guide the arm there (Desk, Programming mode), activate FCI, then click. "
                                        "Reads only, the robot does not move.")
        c3.button("Reset to ready pose", on_click=_home_reset, args=(ss,), width="stretch")
        h1, h2 = st.columns([1.4, 1], vertical_alignment="bottom")
        h1.checkbox("Path clear (it moves joint by joint, not in a straight line), hand on the stop", key="safe_home")
        h2.button("Go to home pose", type="primary", on_click=_go_home, args=(ss,), width="stretch",
                  disabled=not ss.get("safe_home"),
                  help="Moves the robot to the saved home pose with its own joint controller, slowly "
                       "(fastest joint 0.3 rad/s). Stop slows it down smoothly.")
        if data["q_deg"][3] > -30:
            st.warning(f"Joint 4 at {data['q_deg'][3]:.0f}°: the elbow is nearly straight. Cartesian moves can refuse "
                       "to start from there (singular pose). Teach a pose with the elbow clearly bent.")
        st.caption(f"Saved: {_home_text(data['q_deg'])} · from {data['source']}"
                   + (f", {data['stamp']}" if data.get("stamp") else ""))
