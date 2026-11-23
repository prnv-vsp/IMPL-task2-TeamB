"""Board mode: board size and calibration (camera with ArUco markers, or a calibration file), camera check."""
from __future__ import annotations

from .. import services
from ..board import BoardGeometry
from ..vision import render
from ..vision.rectify import annotate, detect_markers, rectify
from . import state


def _load_calibration(ss):
    up = ss.get("calib_upload")
    if up is None:
        return
    try:
        geometry = BoardGeometry.from_calibration(up.getvalue().decode("utf-8"), margin_mm=float(ss.margin),
                                                  marker_size_mm=float(ss.marker_mm))
    except Exception as exc:
        ss.msg = ("error", f"Could not read {up.name}: {exc}")
        return
    geometry.source = up.name
    state.set_board(ss, geometry)
    state.log(ss, f"Board calibration loaded from {up.name}: {geometry.width_mm:.0f} × {geometry.height_mm:.0f} mm")
    ss.msg = ("success", f"Calibration loaded: board {geometry.width_mm:.1f} × {geometry.height_mm:.1f} mm "
                         f"between the marker centres.")


def _forget_calibration(ss):
    ss.calib_T, ss.calib_source, ss.calib_warnings = None, None, []
    state.log(ss, "Board calibration removed: size entered by hand")


def _calibrate_camera(ss):
    ss.msg = ("info", "Camera calibration on the robot comes with Yash's pylibfranka port: it moves to the master "
                      "view, finds the 4 markers and writes the calibration file. Load that file here.")


def page(st):
    ss = st.session_state
    board = state.board(ss)
    with st.sidebar:
        st.subheader("Board")
        st.caption("The board is the rectangle between the centres of the 4 ArUco markers "
                   "(3 top-left, 2 top-right, 1 bottom-right, 0 bottom-left).")
        c1, c2 = st.columns(2)
        calibrated = board.calibrated
        c1.number_input("Width (mm)", 50.0, 2000.0, step=10.0, key="board_w", disabled=calibrated,
                        help="Marker 0 to marker 1, centre to centre.")
        c2.number_input("Height (mm)", 50.0, 2000.0, step=10.0, key="board_h", disabled=calibrated,
                        help="Marker 0 to marker 3, centre to centre.")
        c1.number_input("Margin (mm)", 0.0, 200.0, step=5.0, key="margin",
                        help="Tools stay this far from the edges. The markers sit at the corners.")
        c2.number_input("Marker size (mm)", 10.0, 200.0, step=1.0, key="marker_mm",
                        help="Black square of the printed board markers. Measure it on the print.")
        if calibrated:
            st.caption("Size comes from the calibration. Remove it to type a size.")

    state.message(st)
    left, right = st.columns([1, 1.2], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Calibration**")
            if calibrated:
                st.success(f"Calibrated from {board.source}: {board.width_mm:.1f} × {board.height_mm:.1f} mm.")
                for w in board.warnings:
                    st.warning(w)
                o = board.T_base_drawing[:3, 3]
                n = board.T_base_drawing[:3, 2]
                st.caption(f"Marker 0 at x {o[0]:.3f}, y {o[1]:.3f}, z {o[2]:.3f} m (robot base). "
                           f"Board normal {n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f}.")
                st.button("Remove calibration", on_click=_forget_calibration, args=(ss,), width="stretch")
            else:
                st.info("Not calibrated. The robot needs a calibration before it can draw or erase; "
                        "the UI demo works without.")
            st.button("Calibrate with the camera", on_click=_calibrate_camera, args=(ss,), type="primary",
                      width="stretch", help="Move to the master view, find the 4 markers, fit the plane.")
            st.file_uploader("Load a calibration file (YAML)", type=["yaml", "yml"], key="calib_upload",
                             on_change=_load_calibration, args=(ss,),
                             help="board_calibration.yaml from the camera calibration, or the manual 4-corner one.")
        with st.container(border=True):
            st.markdown("**Markers**")
            st.caption("Print the marker sheet at 100 %, check the 10 cm bar, and stick IDs 0 to 3 with their "
                       "centres on the board corners, upright (top edge of each marker towards marker 3 and 2).")
    with right, st.container(border=True):
        st.markdown("**Camera check**")
        _camera_check(st, board)


def _camera_check(st, board):
    ss = st.session_state

    @st.fragment(run_every=1.0 / max(1, int(ss.get("cam_fps", 5))) if ss.get("live_cam", True) else None)
    def live():
        try:
            frame = services.frame(ss.camera_source, board)
        except services.NotAvailable as exc:
            st.warning(str(exc))
            return
        if frame is None:
            st.caption("No image.")
            return
        markers = detect_markers(frame.image)
        st.image(render.image_to_jpeg_bytes(annotate(frame.image, markers)), width="stretch",
                 caption=f"{len(markers)}/4 markers: " + (", ".join(map(str, sorted(markers))) or "none"))
        view = rectify(frame, board, px_per_mm=1.0)
        if view is None:
            st.warning("Need at least 2 markers in view to rectify the board.")
        else:
            st.image(view.image, width="stretch",
                     caption="Rectified with the markers. Straight board edges and a square grid mean the size is right.")
    live()
