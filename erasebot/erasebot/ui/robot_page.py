"""Robot mode: FR3 connection, which simulator Simulate uses, pen motion settings, camera, setup file, job."""
from __future__ import annotations

import json
import time

from .. import services
from . import state, widgets


def _check(ss):
    try:
        services.runner("real", state.board(ss))
        ss.msg = ("success", f"FR3 at {ss.robot_ip} is ready.")
    except services.NotAvailable as exc:
        ss.msg = ("warning", str(exc))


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
    state.log(ss, f"Setup loaded from {up.name} ({len(loaded)} settings)")
    ss.msg = ("success", f"Loaded {len(loaded)} settings from {up.name}.")


def page(st):
    ss = st.session_state
    with st.sidebar:
        st.subheader("Robot")
        st.text_input("FR3 IP", key="robot_ip", help="Desk: FCI on, brakes open, Franka Hand set as end effector.")
        st.button("Check connection", on_click=_check, args=(ss,), width="stretch")
        st.subheader("Simulate")
        st.radio("Simulate buttons run in", [k for k in services.BACKENDS if k != "real"], key="sim_backend",
                 format_func=services.BACKENDS.get, disabled=services.busy() is not None,
                 help="MuJoCo: Pranav's control loop with physics. UI demo: plays the path back in the app only, "
                      "for trying the UI without the simulator.")
        st.select_slider("Simulation speed", options=[1.0, 2.0, 4.0, 0.0], key="sim_speed",
                         format_func=lambda v: "as fast as possible" if v == 0 else f"{v:g}× real time",
                         help="MuJoCo only. 1× shows the real cycle time.")
        st.subheader("Camera")
        st.selectbox("Camera", list(services.CAMERAS), key="camera_source", format_func=services.CAMERAS.get)
        st.slider("Live view (frames per second)", 1, 15, key="cam_fps",
                  help="How often the live camera views refresh. The camera itself runs at 30 fps; "
                       "more than ~10 makes the page busy.")
        st.subheader("Setup file")
        settings = {k: ss.get(k) for k in state.SETUP_FIELDS}
        st.download_button("Save setup", json.dumps({"erasebot_setup": 1, "settings": settings}, indent=2),
                           file_name=time.strftime("erasebot-setup-%Y%m%d-%H%M.json"), mime="application/json",
                           width="stretch", help="Every setting of all modes, with the calibrations.")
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
        c2.number_input("Lift (mm)", 5.0, 100.0, step=5.0, key="lift_mm", help="Tool height between strokes.")
    with right, st.container(border=True):
        st.markdown("**Safety**")
        st.caption("The control loop stops cleanly on: force along the normal > 25 N, tool below the board, "
                   "tool near the board outside the area, speed > 0.5 m/s, tracking error > 10 cm, tilt > 15°. "
                   "Keep a hand on the external stop on the real robot.")
    _pose_card(st)
    widgets.run_panel(st)
    with st.expander("Log", expanded=True):
        st.code("\n".join(ss.log[:200]) or "Nothing yet.", language=None)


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


def _pose_card(st):
    ss = st.session_state
    from ..robot.pose import MONITOR
    with st.container(border=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.markdown("**Robot pose** · read only, the robot does not move")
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
            cols = st.columns(3)
            cols[0].metric("x / y / z (m)", " / ".join(f"{v:.3f}" for v in p.position))
            cols[1].metric("roll / pitch / yaw (°)", " / ".join(f"{v:.0f}" for v in p.rpy_deg))
            cols[2].metric("Tool from straight down", f"{p.tool_down_deg:.0f}°")
            st.caption("Joints (°): " + ", ".join(f"{v:.1f}" for v in p.q_deg)
                       + f" · external force (N): {', '.join(f'{v:.1f}' for v in p.f_ext)} · mode {p.mode}"
                       + (f" · gripper {p.gripper_mm:.1f} mm" if p.gripper_mm is not None else ""))
        live()
