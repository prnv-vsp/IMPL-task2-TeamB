"""Station mode: the pen stand (DrawBot's stand, 4 slots), the eraser, and the gripper.

- Pens stand in the pen stand. Slot positions are taught by hand (points 1 to 4, gripper open around the adapter).
  Each pen also carries an ArUco marker on its cap, so the grasp can be refined with the camera.
- The eraser lies free (not in the stand). An ArUco marker on its top tells the camera where it is.
Pen and eraser share the same adapter, so the Franka Hand grasps both the same way.
"""
from __future__ import annotations

from .. import services
from ..drawing.strokes import PENS
from ..vision.rectify import annotate, detect_markers
from . import state

SLOT_CHOICES = ["empty", *PENS]
HELD = ["none", "eraser", *PENS]


def _label(c: str) -> str:
    return {"empty": "— empty", "none": "nothing", "eraser": "🧽 eraser"}.get(c, f"🖊 {c} pen")


def slot_check(ss) -> list[str]:
    contents = [ss[f"slot_{i}"] for i in range(1, 5)]
    problems = []
    if not any(c in PENS for c in contents) and ss.held_tool not in PENS:
        problems.append("No slot holds a pen.")
    for c in set(contents) - {"empty"}:
        if contents.count(c) > 1:
            problems.append(f"{_label(c)} is in {contents.count(c)} slots.")
    return problems


def _needs_backend(ss):
    ss.msg = ("info", "Needs the robot backend (pylibfranka): comes with the pick-and-place port.")


def page(st):
    ss = st.session_state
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

    state.message(st)
    with st.container(border=True):
        st.markdown("**Pen stand**")
        for i, col in enumerate(st.columns(4), 1):
            col.selectbox(f"Slot {i}", SLOT_CHOICES, key=f"slot_{i}", format_func=_label)
        for p in slot_check(ss):
            st.warning(p)
        pts = ss.get("stand_points")
        c1, c2 = st.columns([2, 1], vertical_alignment="center")
        if pts:
            c1.success(f"Stand taught ({ss.get('stand_source') or 'setup file'}).")
        else:
            c1.info("Stand not taught yet. One pen for now; more pens go into free slots.")
        c2.button("Teach stand", on_click=_needs_backend, args=(ss,), type="primary", width="stretch",
                  help="Guide the open gripper around the adapter in slot 1 to 4, at grasp height.")

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("**Tools seen by the camera**")
        _tool_markers(st)
    with right, st.container(border=True):
        st.markdown("**Test**")
        c1, c2 = st.columns(2)
        c1.button("Pick pen", on_click=_needs_backend, args=(ss,), width="stretch")
        c2.button("Pick eraser", on_click=_needs_backend, args=(ss,), width="stretch")
        st.button("Put back", on_click=_needs_backend, args=(ss,), width="stretch",
                  disabled=ss.held_tool == "none")
        st.caption("The pen goes back into its slot. The eraser is put down where it was picked up.")


def _tool_markers(st):
    ss = st.session_state
    ids = {int(ss.pen_marker_id): "pen", int(ss.eraser_marker_id): "eraser"}

    @st.fragment(run_every=1.0 if ss.get("live_cam", True) else None)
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
        st.image(annotate(frame.image, found), width="stretch")
        for i, name in ids.items():
            if i in found:
                cx, cy = found[i].mean(axis=0)
                st.caption(f"✅ {name} marker {i} at image px ({cx:.0f}, {cy:.0f})")
            else:
                st.caption(f"— {name} marker {i} not in view")
        st.caption("Positions on the robot come with the camera pose (robot pose + hand-eye calibration).")
    live()
