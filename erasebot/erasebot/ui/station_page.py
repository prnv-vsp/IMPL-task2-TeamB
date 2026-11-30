"""Station mode: the pen stand (DrawBot's stand, 4 slots), the eraser, and the gripper.

The slots can be calibrated three ways (erasebot.station), switchable here:
- Teach:        guide the open gripper around the adapter of each slot in use (one pen: one slot).
- Stand marker: an ArUco marker on the stand + the stand layout gives all 4 slots.
- Pen marker:   the marker on the pen cap gives the slot the pen stands in.
The eraser lies free (not in the stand) and is always found by the marker on its top.
Pen and eraser share the same adapter, so the Franka Hand grasps both the same way.
"""
from __future__ import annotations

from .. import services, station
from ..drawing.strokes import PENS
from ..vision import render
from ..vision.rectify import annotate, detect_markers
from . import state

SLOT_CHOICES = ["empty", *PENS]
HELD = ["none", "eraser", *PENS]
METHODS = {"teach": "Teach", "stand_marker": "Stand marker", "pen_marker": "Pen marker"}


def _label(c: str) -> str:
    return {"empty": "— empty", "none": "nothing", "eraser": "🧽 eraser"}.get(c, f"🖊 {c} pen")


def pen_slots(ss) -> list[int]:
    return [i for i in range(1, 5) if ss[f"slot_{i}"] in PENS]


def layout(ss) -> station.StandLayout:
    return station.StandLayout(marker_id=int(ss.stand_marker_id), marker_size_mm=float(ss.stand_marker_mm),
                               pitch_mm=float(ss.stand_pitch_mm),
                               first_slot_mm=(float(ss.stand_first_x_mm), float(ss.stand_first_y_mm)),
                               grasp_height_mm=float(ss.stand_grasp_h_mm))


def slot_problems(ss) -> list[str]:
    contents = [ss[f"slot_{i}"] for i in range(1, 5)]
    problems = []
    if not pen_slots(ss) and ss.held_tool not in PENS:
        problems.append("No slot holds a pen.")
    for c in set(contents) - {"empty"}:
        if contents.count(c) > 1:
            problems.append(f"{_label(c)} is in {contents.count(c)} slots.")
    missing = [i for i in pen_slots(ss) if str(i) not in (ss.get("stand_slots") or {})]
    if missing:
        problems.append("Not calibrated yet: slot " + ", ".join(map(str, missing)) + ".")
    return problems


# ---------- actions ----------
def _gripper(ss, what):
    from ..robot import gripper_link
    tool = ss.get("grip_tool", "pen")
    try:
        before = gripper_link.expected(tool)
        ss.gripper_state = (gripper_link.status(ss.robot_ip, tool) if what == "status"
                            else gripper_link.action(ss.robot_ip, what, float(ss.grasp_force), tool))
        gs = ss.gripper_state
        if what in ("grasp", "measure") and gs["grasped"] and (before is None or what == "measure"):
            ss.msg = ("success", f"{tool.capitalize()} held at {gs['width_mm']:.1f} mm: saved as the {tool}'s grasp "
                                 "width (config/gripper.json). Next grasps expect it ± 3 mm.")
        if what in ("grasp", "measure") and gs["ok"]:
            ss.held_tool = "eraser" if tool == "eraser" else ss.pen
    except Exception as exc:
        ss.msg = ("error", f"Gripper: {exc}. Robot reachable, FCI on?")


def _needs_robot(ss, what="This"):
    ss.msg = ("info", f"{what} needs the robot backend (pylibfranka): comes with the pick-and-place port.")


def _store(ss, slots: dict, source: str, replace: bool):
    current = {} if replace else station.slots_from_json(ss.get("stand_slots"))
    current.update(slots)
    ss.stand_slots = station.slots_to_json(current)
    ss.stand_source = source
    warnings = station.check_slots(current, float(ss.stand_pitch_mm))
    state.log(ss, f"Pen stand: slot {', '.join(map(str, sorted(slots)))} from {source}")
    ss.msg = ("warning", " ".join(warnings)) if warnings else (
        "success", f"Slot {', '.join(map(str, sorted(slots)))} calibrated ({source}).")


def _camera_view(ss, marker_id: int):
    """The newest frame and the corners of one marker, or an error text."""
    try:
        frame = services.frame(ss.camera_source, state.board(ss), max_age_s=0.0)
    except services.NotAvailable as exc:
        return None, None, str(exc)
    if frame is None:
        return None, None, "The camera returned no image."
    found = detect_markers(frame.image, ids_wanted=(marker_id,))
    if marker_id not in found:
        return frame, None, f"Marker {marker_id} is not in view. Move the camera above it."
    if frame.K is None or frame.T_base_camera is None:
        return frame, found[marker_id], ("Marker found, but its position on the robot needs the camera intrinsics "
                                         "and the camera pose (robot pose + hand-eye). Comes with the real camera "
                                         "and the robot backend.")
    return frame, found[marker_id], None


def _locate_stand(ss):
    frame, corners, error = _camera_view(ss, int(ss.stand_marker_id))
    if error:
        ss.msg = ("warning", error)
        return
    try:
        slots = station.slots_from_camera(corners, layout(ss), frame.K, frame.T_base_camera, frame.dist)
    except ValueError as exc:
        ss.msg = ("error", str(exc))
        return
    _store(ss, slots, "stand marker", replace=True)


def _locate_pen(ss):
    targets = pen_slots(ss)
    if len(targets) != 1:
        ss.msg = ("warning", "Pen marker: set exactly one slot to the pen, then locate it.")
        return
    frame, corners, error = _camera_view(ss, int(ss.pen_marker_id))
    if error:
        ss.msg = ("warning", error)
        return
    try:
        grasp = station.grasp_from_camera(corners, float(ss.pen_marker_mm), float(ss.pen_grasp_below_mm),
                                          frame.K, frame.T_base_camera, frame.dist)
    except ValueError as exc:
        ss.msg = ("error", str(exc))
        return
    _store(ss, {targets[0]: grasp}, "pen marker", replace=False)


def _locate_eraser(ss):
    frame, corners, error = _camera_view(ss, int(ss.eraser_marker_id))
    if error:
        ss.msg = ("warning", error)
        return
    try:
        grasp = station.grasp_from_camera(corners, float(ss.eraser_marker_mm), float(ss.eraser_grasp_below_mm),
                                          frame.K, frame.T_base_camera, frame.dist)
    except ValueError as exc:
        ss.msg = ("error", str(exc))
        return
    ss.eraser_pose = grasp.as_list()
    state.log(ss, "Eraser located with its marker")
    ss.msg = ("success", f"Eraser at x {grasp.x:.3f}, y {grasp.y:.3f}, z {grasp.z:.3f} m.")


def _forget_slots(ss):
    ss.stand_slots, ss.stand_source = {}, None
    state.log(ss, "Pen stand calibration removed")


# ---------- page ----------
def page(st):
    ss = st.session_state
    _sidebar(st)
    state.message(st)

    with st.container(border=True):
        st.markdown("**Pen stand**")
        for i, col in enumerate(st.columns(4), 1):
            col.selectbox(f"Slot {i}", SLOT_CHOICES, key=f"slot_{i}", format_func=_label)
        st.segmented_control("Calibrate the slots with", list(METHODS), key="stand_method", format_func=METHODS.get)
        method = ss.stand_method or "teach"
        if method == "teach":
            _teach_panel(st)
        elif method == "stand_marker":
            _stand_marker_panel(st)
        else:
            _pen_marker_panel(st)
        _slots_summary(st)

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("**Eraser**")
        st.caption("Lies free, not in the stand. Found by the marker on its top, picked from straight above.")
        c1, c2 = st.columns([1, 1], vertical_alignment="bottom")
        c1.number_input("Grasp below the marker (mm)", 0.0, 200.0, step=1.0, key="eraser_grasp_below_mm",
                        help="From the marker surface down to where the fingers close on the adapter.")
        c2.button("Locate eraser", on_click=_locate_eraser, args=(ss,), width="stretch")
        if ss.get("eraser_pose"):
            x, y, z, _ = ss.eraser_pose
            st.caption(f"Last seen at x {x:.3f}, y {y:.3f}, z {z:.3f} m. Located again before each pick.")
        st.markdown("**Gripper (Franka Hand)**")
        from ..robot import gripper_link
        widths = gripper_link.saved()
        st.radio("Tool in the fingers", ["pen", "eraser"], key="grip_tool", horizontal=True,
                 format_func=lambda t: (f"{t} ({widths[t + '_width_mm']:.1f} mm, measured)"
                                        if widths.get(f"{t}_width_mm") else
                                        f"eraser ({gripper_link.ERASER_WIDTH * 1000:.1f} mm)" if t == "eraser"
                                        else "pen (width not measured yet)"),
                 help="The gripper must know the width it closes to: off by more than the tolerance it reports "
                      "the grasp as failed and lets go (the fingers open a little).")
        g1, g2, g3, g4, g5 = st.columns(5)
        for col, what in zip((g1, g2, g3, g4), ("home", "open", "grasp", "measure")):
            col.button(what.capitalize(), on_click=_gripper, args=(ss, what), width="stretch", key=f"grip_{what}",
                       help={"home": "After power-on: open fully and close once (calibrates the width).",
                             "open": "Open to 40 mm: put the tool's adapter between the fingers.",
                             "grasp": "Close on the tool at its width and the grasp force. A tool whose width is not "
                                      "measured yet is held at any width and measured.",
                             "measure": "Close on whatever is there with the grasp force and save the width as the "
                                        "selected tool's (once per pen / eraser adapter)."}[what])
        g5.button("Status", on_click=_gripper, args=(ss, "status"), width="stretch", key="grip_status")
        gs = ss.get("gripper_state")
        if gs:
            exp = (f"expected {gs['expected_mm']:.1f} ± {gs['tol_mm']:.0f} mm" if gs["expected_mm"] is not None
                   else "width not measured yet")
            (st.success if gs["ok"] else st.warning)(
                f"{gs['tool']}: {gs['width_mm']:.1f} mm, grasped {gs['grasped']} ({exp})"
                + ("" if gs["ok"] else ": not held. Is the adapter between the fingers? New pen / eraser: Measure."))
        st.markdown("**Test**")
        c1, c2, c3 = st.columns(3)
        c1.button("Pick pen", on_click=_needs_robot, args=(ss, "Picking"), width="stretch")
        c2.button("Pick eraser", on_click=_needs_robot, args=(ss, "Picking"), width="stretch")
        c3.button("Put back", on_click=_needs_robot, args=(ss, "Putting back"), width="stretch",
                  disabled=ss.held_tool == "none")
    with right, st.container(border=True):
        st.markdown("**Markers seen by the camera**")
        _tool_markers(st)


def _sidebar(st):
    with st.sidebar:
        st.subheader("Gripper (Franka Hand)")
        st.number_input("Adapter diameter (mm)", 10.0, 60.0, step=0.5, key="adapter_mm",
                        help="Where the fingers close on the pen and eraser adapter. About 1 mm more than DrawBot's.")
        c1, c2 = st.columns(2)
        c1.number_input("Grasp force (N)", 5.0, 70.0, step=5.0, key="grasp_force")
        c2.number_input("Finger speed (m/s)", 0.01, 0.1, step=0.01, key="grasp_speed", format="%.2f")
        st.number_input("Approach height (mm)", 20.0, 200.0, step=5.0, key="approach_mm",
                        help="Straight down from this height to grasp, and straight up after.")
        st.selectbox("In the gripper now", HELD, key="held_tool", format_func=_label,
                     help="A job puts this back first if it needs the other tool.")
        st.subheader("Tool markers")
        c1, c2 = st.columns(2)
        c1.number_input("Pen marker ID", 0, 49, step=1, key="pen_marker_id")
        c2.number_input("Pen marker (mm)", 5.0, 50.0, step=0.5, key="pen_marker_mm", help="Black square, on the cap.")
        c1.number_input("Eraser marker ID", 0, 49, step=1, key="eraser_marker_id")
        c2.number_input("Eraser marker (mm)", 5.0, 50.0, step=0.5, key="eraser_marker_mm",
                        help="Black square, on top of the eraser.")


def _teach_panel(st):
    ss = st.session_state
    st.caption("Guide the open gripper around the adapter at grasp height and record. "
               "Only the slots in use need teaching: with one pen, one slot.")
    c1, c2 = st.columns([1, 1], vertical_alignment="bottom")
    options = pen_slots(ss) or [1, 2, 3, 4]
    if ss.get("teach_slot") not in options:
        ss.teach_slot = options[0]
    names = {i: f"Slot {i} · {_label(ss[f'slot_{i}'])}" for i in options}   # computed now, not inside the widget
    c1.selectbox("Slot", options, key="teach_slot", format_func=names.get)
    c2.button("Record this slot", on_click=_needs_robot, args=(ss, "Recording the gripper pose"), type="primary",
              width="stretch", help="Reads the TCP pose (position and heading) from the robot in guiding mode.")


def _stand_marker_panel(st):
    ss = st.session_state
    st.caption("A marker on the stand, seen from above, gives all 4 slots. Measure the layout once on the stand: "
               "slot 1 relative to the marker centre, along the marker's x (right) and y (up) edges.")
    c = st.columns(3)
    c[0].number_input("Marker ID", 0, 49, step=1, key="stand_marker_id")
    c[1].number_input("Marker (mm)", 5.0, 100.0, step=0.5, key="stand_marker_mm")
    c[2].number_input("Slot pitch (mm)", 10.0, 150.0, step=1.0, key="stand_pitch_mm")
    c[0].number_input("Slot 1, x (mm)", -300.0, 300.0, step=1.0, key="stand_first_x_mm")
    c[1].number_input("Slot 1, y (mm)", -300.0, 300.0, step=1.0, key="stand_first_y_mm")
    c[2].number_input("Grasp height (mm)", 0.0, 300.0, step=1.0, key="stand_grasp_h_mm",
                      help="Grasp point above the marker surface.")
    st.button("Locate stand with the camera", on_click=_locate_stand, args=(ss,), type="primary", width="stretch")


def _pen_marker_panel(st):
    ss = st.session_state
    st.caption("The marker on the pen cap, seen from above, gives the slot the pen stands in "
               "(the slot set to the pen above). No stand layout needed.")
    c1, c2 = st.columns([1, 1], vertical_alignment="bottom")
    c1.number_input("Grasp below the cap marker (mm)", 0.0, 200.0, step=1.0, key="pen_grasp_below_mm",
                    help="From the cap marker surface down to where the fingers close on the adapter.")
    c2.button("Locate pen with the camera", on_click=_locate_pen, args=(ss,), type="primary", width="stretch")


def _slots_summary(st):
    ss = st.session_state
    slots = station.slots_from_json(ss.get("stand_slots"))
    for p in slot_problems(ss):
        st.warning(p)
    if not slots:
        return
    rows = [f"Slot {k}: x {s.x:.3f}, y {s.y:.3f}, z {s.z:.3f} m, heading {s.yaw * 57.2958:.0f}°"
            for k, s in sorted(slots.items())]
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.caption(f"Calibrated with {ss.get('stand_source') or 'setup file'}:  \n" + "  \n".join(rows))
    c2.button("Forget", on_click=_forget_slots, args=(ss,), width="stretch")
    for w in station.check_slots(slots, float(ss.stand_pitch_mm)):
        st.warning(w)


def _tool_markers(st):
    ss = st.session_state
    ids = {int(ss.pen_marker_id): "pen", int(ss.eraser_marker_id): "eraser", int(ss.stand_marker_id): "stand"}

    @st.fragment(run_every=1.0 / max(1, int(ss.get("cam_fps", 5))) if ss.get("live_cam", True) else None)
    def live():
        try:
            frame = services.frame(ss.camera_source, state.board(ss))
        except services.NotAvailable as exc:
            st.warning(str(exc))
            return
        if frame is None:
            st.caption("No image.")
            return
        found = detect_markers(frame.image, ids_wanted=tuple(ids))
        st.image(render.image_to_jpeg_bytes(annotate(frame.image, found)), width="stretch")
        st.caption(f"{frame.source} · " + " · ".join(f"{'✅' if i in found else '—'} {name} ({i})" for i, name in ids.items()))
    live()
