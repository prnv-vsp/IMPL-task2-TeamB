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
                 help="MuJoCo: the real control loop with physics. UI demo: plays the path back in the app only, "
                      "for trying the UI without the simulator.")
        st.subheader("Camera")
        st.selectbox("Camera", list(services.CAMERAS), key="camera_source", format_func=services.CAMERAS.get)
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
    widgets.run_panel(st)
    with st.expander("Log", expanded=True):
        st.code("\n".join(ss.log[:200]) or "Nothing yet.", language=None)
