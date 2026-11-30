"""Board mode: board size and calibration (camera with ArUco markers, or a calibration file), camera check."""
from __future__ import annotations

import time

from .. import services
from ..board import BoardGeometry
from ..vision import render
from ..vision.rectify import annotate, detect_markers, layout_problem, rectify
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
    ss.calib_T, ss.calib_T_eraser, ss.calib_source, ss.calib_warnings = None, None, None, []
    state.log(ss, "Board calibration removed: size entered by hand")


def _calibrate_camera(ss):
    """Yash's one-shot calibration: robot pose + D435 images of the 4 markers -> board plane and frame."""
    from .. import calibration
    from ..robot.pose import MONITOR, connect
    board = state.board(ss)

    def read_frame():
        f = services.frame(ss.camera_source, board, max_age_s=0.0)
        if f is None or f.K is None:
            raise ValueError("Needs the D435 (camera with intrinsics), not the simulated camera.")
        return f

    try:
        if MONITOR.running and MONITOR.ip == ss.robot_ip and MONITOR.raw is not None:
            def read_state():
                time.sleep(0.15)                       # the monitor refreshes at 10 Hz
                return MONITOR.raw
        else:
            robot, _ = connect(ss.robot_ip)
            read_state = robot.read_once
        cal = calibration.run_on_robot(read_state, read_frame, float(ss.marker_mm))
        path = calibration.save(cal, f"camera (ArUco, D435), EraseBot UI, marker {ss.marker_mm:g} mm")
        geometry = BoardGeometry.from_calibration(path, margin_mm=float(ss.margin), marker_size_mm=float(ss.marker_mm))
    except Exception as exc:
        ss.msg = ("error", f"Calibration failed: {exc}")
        return
    geometry.warnings = list(cal.warnings) + list(geometry.warnings)
    state.set_board(ss, geometry)
    ss.calib_report = {"triples": [(list(map(int, t)), ang, off) for t, _, ang, off in cal.triples],
                       "residuals": cal.residuals_mm, "frames": cal.frames_used}
    state.log(ss, f"Board calibrated with the camera: {geometry.width_mm:.1f} × {geometry.height_mm:.1f} mm")
    ss.msg = ("success", f"Board calibrated: {geometry.width_mm:.1f} × {geometry.height_mm:.1f} mm, saved to "
                         f"config/board_calibration.local.yaml.")


def load_saved_calibration(ss):
    """Once per session: take config/board_calibration.local.yaml if there is one."""
    from .. import calibration
    if ss.get("calib_checked"):
        return
    ss.calib_checked = True
    if ss.get("calib_T") is None and calibration.CONFIG.exists():
        try:
            g = BoardGeometry.from_calibration(calibration.CONFIG, margin_mm=float(ss.margin),
                                               marker_size_mm=float(ss.marker_mm))
            g.source = "config/board_calibration.local.yaml"
            state.set_board(ss, g)
            import yaml                                  # the eraser length its plane was touched with
            data = yaml.safe_load(calibration.CONFIG.read_text()) or {}
            te, tp = data.get("touch_eraser") or {}, data.get("touch") or {}
            if te.get("pad_below_hand_tcp_mm"):
                ss.eraser_tip_mm = float(te["pad_below_hand_tcp_mm"])
            if tp.get("pen_tip_below_hand_tcp_mm"):                          # the pen length its plane was touched with
                ss.pen_tip_mm = float(tp["pen_tip_below_hand_tcp_mm"])
        except Exception as exc:
            ss.msg = ("warning", f"config/board_calibration.local.yaml could not be read: {exc}")


MEASURE_FRAMES = 20            # "Measure now": frames averaged (~1 s)
LIVE_WINDOW = 15               # auto: median over the last live measurements
APPLY_MM = 2.0                 # auto: follow the markers when the size changes by more than this
SKEW_WARN_MM = 10.0


def _store_size(ss, result, how):
    ss.size_meas = {"w": round(result.width_mm, 1), "h": round(result.height_mm, 1), "edges": result.edges_mm,
                    "skew": result.skew_mm, "frames": result.frames, "how": how, "stamp": time.strftime("%H:%M:%S")}


def apply_measured(ss):
    """Before the sidebar widgets exist: the board size follows the markers (auto, not calibrated)."""
    m = ss.get("size_meas")
    if not ss.get("auto_size") or ss.get("calib_T") is not None or not m:
        return
    if abs(ss.board_w - m["w"]) > 0.05 or abs(ss.board_h - m["h"]) > 0.05:
        ss.board_w, ss.board_h = m["w"], m["h"]


def _measure_now(ss):
    from ..vision.board_size import measure
    board = state.board(ss)
    frames = []
    try:
        for _ in range(MEASURE_FRAMES):
            frames.append(services.frame(ss.camera_source, board, max_age_s=0.0))
            time.sleep(0.05)
        result = measure(frames, float(ss.marker_mm))
    except (services.NotAvailable, ValueError) as exc:
        ss.msg = ("error", f"Could not measure the board: {exc}")
        return
    _store_size(ss, result, f"{result.frames} frames")
    if ss.get("calib_T") is None:
        ss.board_w, ss.board_h = round(result.width_mm, 1), round(result.height_mm, 1)
    state.log(ss, f"Board measured with the camera: {result.width_mm:.1f} × {result.height_mm:.1f} mm")
    ss.msg = ("success", f"Board {result.width_mm:.1f} × {result.height_mm:.1f} mm between the marker centres.")


def page(st):
    ss = st.session_state
    board = state.board(ss)
    with st.sidebar:
        st.subheader("Board")
        st.caption("The board is the rectangle between the centres of the 4 ArUco markers "
                   "(3 top-left, 2 top-right, 1 bottom-right, 0 bottom-left).")
        calibrated = board.calibrated
        st.toggle("Size from the markers (camera)", key="auto_size", disabled=calibrated,
                  help="Measures marker 0 -> 1 and 0 -> 3 with the D435 (needs its intrinsics and the right marker "
                       "size) and follows changes. Off: type the size.")
        c1, c2 = st.columns(2)
        fixed = calibrated or ss.auto_size
        c1.number_input("Width (mm)", 50.0, 2000.0, step=10.0, key="board_w", disabled=fixed,
                        help="Marker 0 to marker 1, centre to centre.")
        c2.number_input("Height (mm)", 50.0, 2000.0, step=10.0, key="board_h", disabled=fixed,
                        help="Marker 0 to marker 3, centre to centre.")
        c1.number_input("Margin (mm)", 0.0, 200.0, step=5.0, key="margin",
                        help="Tools stay this far from the edges. The markers sit at the corners.")
        c2.number_input("Marker size (mm)", 10.0, 200.0, step=1.0, key="marker_mm",
                        help="Black square of the printed board markers. Measure it on the print.")
        if calibrated:
            st.caption("Size comes from the calibration. Remove it to type a size.")

    state.message(st)
    if board.calibrated:
        where = f"calibration ({board.source})"
    elif ss.get("auto_size") and ss.get("size_meas"):
        where = f"measured with the camera ({ss.size_meas['how']}, {ss.size_meas['stamp']})"
    else:
        where = "typed in"
    c = st.columns([1, 1, 2.5], vertical_alignment="bottom")
    c[0].metric("Width (marker 0 → 1)", f"{board.width_mm:.1f} mm")
    c[1].metric("Height (marker 0 → 3)", f"{board.height_mm:.1f} mm")
    c[2].caption(f"Board size between the marker centres, from the {where}.")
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
                st.markdown("**Check it** · dry run of a 100 mm square 50 mm above the board")
                st.caption("Nothing is touched. Measure the tool height with a ruler at the 4 corners: "
                           "50 mm everywhere means the calibration is right.")
                k1, k2 = st.columns([1, 1.3], vertical_alignment="bottom")
                k1.button("Simulate check", on_click=_check_square, args=(ss, False), width="stretch")
                with k2:
                    st.checkbox("Area clear, hand on the stop", key="safe_check")
                    st.button("Check on the robot", on_click=_check_square, args=(ss, True), type="primary",
                              width="stretch", disabled=not ss.get("safe_check"))
            else:
                st.info("Not calibrated. The robot needs a calibration before it can draw or erase; "
                        "the UI demo works without.")
            st.button("Calibrate with the camera", on_click=_calibrate_camera, args=(ss,), type="primary",
                      width="stretch",
                      help="Guide the arm (Desk) until the camera sees all 4 markers fully, activate FCI, hold "
                           "still, click. Reads the robot pose and ~1 s of images; the robot does not move.")
            rep = ss.get("calib_report")
            if calibrated and rep:
                st.caption("Planes through each 3 markers (should agree to a fraction of a degree):  \n" +
                           "  \n".join(f"markers {t}: {ang:.2f}° off, 4th marker {off:+.1f} mm off"
                                        for t, ang, off in rep["triples"]))
            st.file_uploader("Load a calibration file (YAML)", type=["yaml", "yml"], key="calib_upload",
                             on_change=_load_calibration, args=(ss,),
                             help="board_calibration.yaml from the camera calibration, or the manual 4-corner one.")
        if calibrated:
            _touch_card(st, board)
        with st.container(border=True):
            st.markdown("**Size from the camera**")
            st.button("Measure now", on_click=_measure_now, args=(ss,), width="stretch",
                      help="Hold the camera still above the board, all 4 markers in view. Averages about 1 s.")
            m = ss.get("size_meas")
            if m:
                e = m["edges"]
                st.caption(f"{m['w']:.1f} × {m['h']:.1f} mm ({m['how']}, {m['stamp']}) · edges 0→1 {e['01']:.0f}, "
                           f"3→2 {e['32']:.0f}, 0→3 {e['03']:.0f}, 1→2 {e['12']:.0f} mm")
                if m["skew"] > SKEW_WARN_MM:
                    st.warning(f"Opposite edges differ by {m['skew']:.0f} mm: the markers are not a rectangle, or a "
                               "marker is printed at another size. Check with a tape measure.")
            else:
                st.caption("Not measured yet (needs the D435).")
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
                 caption=f"{frame.source} · {len(markers)}/4 markers: " + (", ".join(map(str, sorted(markers))) or "none"))
        problem = layout_problem(markers)
        if problem:
            st.error(problem)
            return
        if ss.get("auto_size") and not board.calibrated and frame.K is not None and len(markers) == 4:
            _follow_markers(st, ss, frame)
        view = rectify(frame, board, px_per_mm=1.0)
        if view is None:
            st.warning("Need at least 2 markers in view to rectify the board.")
        else:
            st.image(view.image, width="stretch",
                     caption="Rectified with the markers. Straight board edges and a square grid mean the size is right.")
        _plane_text(st, ss, board, frame)
    live()


def _follow_markers(st, ss, frame):
    """Auto size: measure every live frame, median over the last few, apply when it changed noticeably."""
    from ..vision.board_size import measure
    try:
        r = measure([frame], float(ss.marker_mm))
    except ValueError:
        return
    buf = ss.setdefault("size_buf", [])
    buf.append((r.width_mm, r.height_mm, r.edges_mm, r.skew_mm))
    del buf[:-LIVE_WINDOW]
    if len(buf) < 5:
        return
    import numpy as np
    w, h = float(np.median([b[0] for b in buf])), float(np.median([b[1] for b in buf]))
    edges = {k: float(np.median([b[2][k] for b in buf])) for k in buf[0][2]}
    if abs(w - ss.board_w) > APPLY_MM or abs(h - ss.board_h) > APPLY_MM or not ss.get("size_meas"):
        from ..vision.board_size import BoardSize
        _store_size(ss, BoardSize(w, h, edges, max(abs(edges["01"] - edges["32"]), abs(edges["03"] - edges["12"])),
                                  len(buf)), "live")
        st.rerun()             # whole page: the sidebar and the board follow the new size


def _plane_text(st, ss, board, frame):
    """The board plane: from the calibration (robot base frame) and live from the camera (camera frame)."""
    from ..vision.board_size import plane_from_frame
    eq = board.plane_equations()
    if eq:
        st.markdown("**Board plane** · robot base frame, metres (calibration)")
        st.code(f"{eq[0]}\n{eq[1]}", language=None)
    p = plane_from_frame(frame, float(ss.marker_mm))
    if p is None:
        if not eq:
            st.caption("Board plane: needs the D435 (intrinsics) and all 4 markers in view, or a calibration.")
        return
    st.markdown("**Board plane** · camera frame, mm (live, from the 4 markers)")
    res = ", ".join(f"{i}: {r:+.1f}" for i, r in p.residuals_mm.items())
    st.code(f"{p.equation()}\nmarker distance from the plane (mm): {res}\n"
            f"tilt to the camera axis: {p.tilt_deg:.1f}°", language=None)


# ---------- touch calibration (pen tip or eraser pad on the board, Yash's method on Pranav's control loop) ----------
# Each tool gets its own touched plane (Yash: tcp_calibration.py for the pen, tcp_calibration_duster.py for the pad):
# a tool-length error moves all its contacts by the same amount, so a tool works right on the plane IT touched.
#   pen    -> T_base_drawing (+ "touch", "board")          used for drawing
#   eraser -> T_base_drawing_eraser (+ "touch_eraser")     used for erasing
TOUCH_TOOL_NAME = {"pen": "pen tip", "eraser": "eraser pad"}


def _touch_settings(ss, backend):
    from ..contracts import JobSettings
    from .drawing_page import station_settings
    return JobSettings(backend=backend, tool=ss.touch_tool, pen=ss.pen, robot_ip=ss.robot_ip,
                       extra={"mode": "touch", "touch_speed": float(ss.touch_speed_mm) / 1000,
                              "touch_contact_n": float(ss.touch_contact_n), "touch_stop_n": float(ss.touch_stop_n),
                              **state.real_controller(ss),
                              "station": station_settings(ss), "sim_speed": float(ss.sim_speed),
                              "sim_fps": int(ss.sim_fps), "sim_view": ss.sim_display in ("app", "both"),
                              "sim_window": ss.sim_display in ("window", "both")})


def _touch_start(ss, real: bool):
    from ..drawing.strokes import StrokeList
    from . import widgets
    backend = "real" if real else ss.sim_backend
    if backend == "fake":
        ss.msg = ("warning", "The touch calibration needs the MuJoCo simulation (Robot mode → Simulate buttons run "
                             "in), not the UI demo.")
        return
    ss.touch_report = None
    ss.touch_job_tool = ss.touch_tool
    board = state.board(ss)
    widgets.start_job(ss, StrokeList(board.width_mm, board.height_mm, None, []), _touch_settings(ss, backend),
                      f"Touch calibration, {ss.touch_tool}" + (" (robot)" if real else " (simulation)"))


ERASER_CALIB_OUT = "eraser_calibration.local.yaml"      # in erasebot/config (not tracked by git)
PEN_CALIB_OUT = "pen_calibration.local.yaml"
CALIB_OUT = {"eraser": ERASER_CALIB_OUT, "pen": PEN_CALIB_OUT}


def _pen_calib_start(ss):
    """Pen on the robot: Yash's calibration/tcp_calibration.py, as run on the command line."""
    from .. import calibration
    from ..contracts import JobSettings
    from ..drawing.strokes import StrokeList
    from . import widgets
    from .drawing_page import station_settings
    if not calibration.CONFIG.exists():
        ss.msg = ("error", "No board calibration yet: calibrate the board with the camera first.")
        return
    ss.touch_report = None
    ss.touch_job_tool = "pen"
    board = state.board(ss)
    settings = JobSettings(backend="real", tool="pen", pen=ss.pen, robot_ip=ss.robot_ip,
                           extra={"mode": "pen_calib", "board_file": str(calibration.CONFIG),
                                  "out_file": str(calibration.CONFIG.with_name(PEN_CALIB_OUT)),
                                  "pen_length_m": float(ss.pen_tip_mm) / 1000,
                                  "contact_force_n": float(ss.touch_contact_n),
                                  "stop_force_n": float(ss.touch_stop_n),
                                  "speed_m_s": float(ss.touch_speed_mm) / 1000,
                                  **state.real_controller(ss), "station": station_settings(ss)})
    widgets.start_job(ss, StrokeList(board.width_mm, board.height_mm, None, []), settings,
                      "Touch calibration, pen (robot, Yash's tcp_calibration.py)")


def _pen_calib_report(res: dict) -> dict:
    """Yash's tcp_calibration yaml -> the UI's touch report (heights against the camera plane)."""
    c = res["pen_calib"]
    tp = c["touched_plane"]
    heights = [float(x["from_camera_plane_mm"]) for x in c["contacts"]]
    return {"backend": "real", "tool": "pen", "names": [x["point"] for x in c["contacts"]], "heights": heights,
            "fmax": [float(x["peak_force_N"]) for x in c["contacts"]], "ok": True,
            "offset": float(sum(heights) / len(heights)), "tilt": float(c["angle_to_camera_plane_deg"]),
            "residuals": [float(r) for r in c["residuals_mm"]], "n": [float(v) for v in tp["n"]], "d": float(tp["d"]),
            "contacts": [[float(v) for v in x["position"]] for x in c["contacts"]],
            "pen_length_mm": float(c["pen_length_nominal"]) * 1000,
            "method": f"Yash's tcp_calibration.py (pen tip touched {len(heights)} points, pen "
                      f"{float(c['pen_length_nominal']) * 1000:.1f} mm, {c['stamp']})"}


def _calib_report(res: dict) -> dict:
    return _pen_calib_report(res) if "pen_calib" in res else _eraser_calib_report(res)


def _eraser_calib_start(ss):
    """Eraser on the robot: Yash's calibration/tcp_calibration_duster.py, as run on the command line."""
    from .. import calibration
    from ..contracts import JobSettings
    from ..drawing.strokes import StrokeList
    from . import widgets
    from .drawing_page import station_settings
    if not calibration.CONFIG.exists():
        ss.msg = ("error", "No board calibration yet: calibrate the board with the camera first.")
        return
    ss.touch_report = None
    ss.touch_job_tool = "eraser"
    board = state.board(ss)
    settings = JobSettings(backend="real", tool="eraser", pen=ss.pen, robot_ip=ss.robot_ip,
                           extra={"mode": "eraser_calib", "board_file": str(calibration.CONFIG),
                                  "out_file": str(calibration.CONFIG.with_name(ERASER_CALIB_OUT)),
                                  "pad_offset_m": float(ss.eraser_tip_mm) / 1000,
                                  "offset_m": float(ss.eraser_cal_offset_mm) / 1000,
                                  "below_m": float(ss.eraser_cal_below_mm) / 1000,
                                  "stop_force_n": float(ss.eraser_cal_stop_n),
                                  **state.real_controller(ss), "station": station_settings(ss)})
    widgets.start_job(ss, StrokeList(board.width_mm, board.height_mm, None, []), settings,
                      "Touch calibration, eraser (robot, Yash's tcp_calibration_duster.py)")


def _load_last_eraser_calib(ss, tool="eraser"):
    import yaml
    from .. import calibration
    try:
        data = yaml.safe_load(calibration.CONFIG.with_name(CALIB_OUT[tool]).read_text())
        ss.touch_report = _calib_report({f"{tool}_calib": data})
    except Exception as exc:
        ss.msg = ("error", f"Could not read the last {tool} calibration: {exc}")
        return
    ss.msg = ("success", f"Last {tool} calibration loaded ({data.get('stamp')}): press 'Use the touched plane for "
                         f"{'erasing' if tool == 'eraser' else 'drawing'}' to use it.")


def _eraser_calib_report(res: dict) -> dict:
    """Yash's duster_calibration yaml -> the UI's touch report (heights against the plane it was given)."""
    c = res["eraser_calib"]
    pn = c["plane_normal_form"]
    heights = [float(x["from_board_plane_mm"]) for x in c["contacts"]]
    return {"backend": "real", "tool": "eraser", "names": [x["point"] for x in c["contacts"]], "heights": heights,
            "fmax": [float(x["peak_force_N"]) for x in c["contacts"]], "ok": True,
            "offset": float(sum(heights) / len(heights)), "tilt": float(c["angle_to_board_plane_deg"]),
            "residuals": [float(r) for r in c["residuals_mm"]], "n": [float(v) for v in pn["n"]], "d": float(pn["d"]),
            "contacts": [[float(v) for v in x["position"]] for x in c["contacts"]],
            "pad_offset_mm": float(c["pad_offset_nominal"]) * 1000,
            "method": f"Yash's tcp_calibration_duster.py ({c['method']}, {c['stamp']})"}


def _touch_finished(ss):
    def done(status):
        from . import widgets
        if not ss.get("run_name", "").startswith("Touch"):
            return
        res = getattr(widgets._runner(ss), "result", None)
        if res is None:
            return
        if isinstance(res, dict) and ("eraser_calib" in res or "pen_calib" in res):       # Yash's scripts
            ss.touch_report = _calib_report(res)
            return
        from ..robot import link
        from ..robot.touch import fit_touched
        tool = ss.get("touch_job_tool", "pen")
        board = link.board_for(state.board(ss), ss.run_backend, tool)
        rep = {"backend": ss.run_backend, "tool": tool, "names": res.names, "heights": res.heights_mm,
               "fmax": [float(f) for f in res.forces_max], "ok": res.ok}
        if res.ok:
            f = fit_touched(res, board)
            rep.update(offset=f["offset_mm"], tilt=f["tilt_deg"], residuals=f["residuals_mm"],
                       n=[float(v) for v in f["n"]], d=f["d"],
                       contacts=[None if c is None else [float(v) for v in c] for c in res.contacts])
        ss.touch_report = rep
    return done


def _touch_apply(ss):
    """Write the touched plane of the tool into config/board_calibration.local.yaml and use it."""
    import numpy as np
    import yaml
    from .. import calibration
    from ..robot.touch import touched_frame
    rep = ss.get("touch_report")
    if not rep or not rep.get("ok") or not calibration.CONFIG.exists():
        ss.msg = ("error", "Nothing to apply: run the touch calibration first (and calibrate with the camera).")
        return
    tool = rep.get("tool", "pen")
    data = yaml.safe_load(calibration.CONFIG.read_text())
    T_cam = np.asarray(data.get("T_base_drawing_camera", data["T_base_drawing"]), float)
    T_touched = touched_frame(T_cam, rep["n"], rep["d"]).tolist()
    section = {"method": rep.get("method") or f"{TOUCH_TOOL_NAME[tool]} touched "
                         f"{sum(h is not None for h in rep['heights'])} points ({rep['backend']}), stop at "
                         f"{ss.touch_stop_n:g} N",
               "contacts_base": [c for c in rep["contacts"] if c is not None],
               "plane_normal_form": {"n": rep["n"], "d": rep["d"], "equation": "n . p + d = 0"},
               "offset_to_camera_plane_mm": rep["offset"], "tilt_to_camera_plane_deg": rep["tilt"],
               "residuals_mm": rep["residuals"]}
    if tool == "eraser":
        if rep.get("pad_offset_mm"):                  # the plane holds for the eraser length it was touched with
            section["pad_below_hand_tcp_mm"] = rep["pad_offset_mm"]
            ss.eraser_tip_mm = rep["pad_offset_mm"]
        data["T_base_drawing_eraser"] = T_touched
        data["touch_eraser"] = section
    else:
        if rep.get("pen_length_mm"):                  # the plane holds for the pen length it was touched with
            section["pen_tip_below_hand_tcp_mm"] = rep["pen_length_mm"]
            ss.pen_tip_mm = rep["pen_length_mm"]
        mc = data["marker_centres_base"]
        centres = {i: np.asarray(mc[i] if i in mc else mc[str(i)], float) for i in (0, 1, 2, 3)}
        data["board"] = calibration.board_section(centres, rep["n"], rep["d"])
        data["T_base_drawing_camera"] = T_cam.tolist()
        data["T_base_drawing"] = T_touched
        data["touch"] = section
    calibration.CONFIG.write_text(yaml.safe_dump(data, sort_keys=False))
    _reload_board(ss, "touched plane")
    state.log(ss, f"Touched plane ({tool}) applied: {rep['offset']:+.1f} mm, {rep['tilt']:.2f}° against the "
                  "camera plane")
    ss.msg = ("success", f"{'Erasing' if tool == 'eraser' else 'Drawing'} now uses the plane the "
                         f"{TOUCH_TOOL_NAME[tool]} touched (saved in config/board_calibration.local.yaml).")


def _save_standard(ss):
    from .. import calibration
    if not calibration.CONFIG.exists():
        ss.msg = ("error", "No calibration on this PC to save.")
        return
    saved = calibration.save_as_standard()
    state.log(ss, f"Calibration saved as the team standard ({saved})")
    ss.msg = ("success", "Saved as the team standard (erasebot/config/board_calibration.yaml). Commit and push it: "
                         "git add erasebot/config/board_calibration.yaml && git commit -m \"Calibration standard\" "
                         "&& git push")


def _reload_board(ss, what):
    from .. import calibration
    g = BoardGeometry.from_calibration(calibration.CONFIG, margin_mm=float(ss.margin),
                                       marker_size_mm=float(ss.marker_mm))
    g.source = f"config/board_calibration.local.yaml ({what})"
    state.set_board(ss, g)


def _touch_undo(ss, tool="pen"):
    import yaml
    from .. import calibration
    data = yaml.safe_load(calibration.CONFIG.read_text())
    if tool == "eraser":
        data.pop("T_base_drawing_eraser", None)
        data.pop("touch_eraser", None)
        calibration.CONFIG.write_text(yaml.safe_dump(data, sort_keys=False))
        _reload_board(ss, "touched plane" if "touch" in data else "camera")
        ss.msg = ("success", "The eraser uses the drawing plane again.")
        return
    if "T_base_drawing_camera" not in data:
        return
    data["T_base_drawing"] = data.pop("T_base_drawing_camera")
    data.pop("touch", None)
    data.pop("board", None)
    calibration.CONFIG.write_text(yaml.safe_dump(data, sort_keys=False))
    calibration.add_board_section()                       # the camera plane's corners again
    _reload_board(ss, "camera")
    ss.msg = ("success", "Drawing is back on the camera plane.")


def _touch_card(st, board):
    import yaml
    from .. import calibration
    from . import widgets
    ss = st.session_state
    with st.container(border=True):
        st.markdown("**Touch calibration** · pen tip or eraser pad on the board")
        st.caption("The tool touches 5 points (centre, and 25 % in from each marker) slowly along the board normal "
                   "and stops at the stop force. The plane through the contacts is where the tool really meets the "
                   "board: accurate to ~0.1 mm, the camera plane only to a few mm. Each tool gets its own plane "
                   "(a tool-length error shifts all its contacts alike): the pen's is used for drawing, the "
                   "eraser's for erasing.")
        st.radio("Tool", ["pen", "eraser"], key="touch_tool", horizontal=True,
                 format_func={"pen": "Pen", "eraser": "Eraser"}.get)
        if ss.touch_tool == "pen":
            st.number_input("Pen tip below the hand TCP (mm)", 20.0, 250.0, step=1.0, key="pen_tip_mm",
                            help="Nominal pen length: hand TCP (between the fingertips, at their tip) down to the pen "
                                 "tip. Yash's touch-off (--pen-length) and drawing use it; a few mm off is fine: the "
                                 "touched plane is measured for this length.")
        if ss.touch_tool == "eraser":
            st.number_input("Eraser pad below the hand TCP (mm)", 10.0, 250.0, step=1.0, key="eraser_tip_mm",
                            help="Measure with a ruler: from the hand TCP (the middle between the fingertips' inner faces, at their tip) down to the eraser pad face. Too short and the pad hits the board while the robot thinks it is still above it (measured on the FR3 by Yash's touch-off: 40.4 mm).")
        with st.expander("Settings"):
            c1, c2, c3 = st.columns(3)
            c1.number_input("Speed (mm/s)", 1.0, 20.0, step=1.0, key="touch_speed_mm")
            c2.number_input("Contact at (N)", 0.3, 5.0, step=0.1, key="touch_contact_n")
            c3.number_input("Stop at (N)", 0.5, 10.0, step=0.5, key="touch_stop_n",
                            help="Each descent stops above this force (pen: 1.5 N, the pen's spring is soft). Must be "
                                 "above 'Contact at'.")
            if ss.touch_tool == "eraser":
                st.caption("Eraser on the robot: Yash's tcp_calibration_duster.py (descents at 2 mm/s, contact at "
                           "1 N), with these settings:")
                e1, e2, e3 = st.columns(3)
                e1.number_input("Offset plane above the board (mm)", 3.0, 50.0, step=1.0, key="eraser_cal_offset_mm",
                                help="--offset: the pad moves between the points this high above the board plane.")
                e2.number_input("Search below the board (mm)", 0.0, 50.0, step=1.0, key="eraser_cal_below_mm",
                                help="--below: a descent finding no force this far past the plane stops the script.")
                e3.number_input("Press to (N)", 2.0, 15.0, step=1.0, key="eraser_cal_stop_n",
                                help="--stop-force: each descent presses until this force.")
        c1, c2 = st.columns([1, 1.3], vertical_alignment="bottom")
        c1.button("Simulate touch", on_click=_touch_start, args=(ss, False), width="stretch")
        with c2:
            st.checkbox(f"{'Eraser' if ss.touch_tool == 'eraser' else 'Pen'} in the gripper, area clear, "
                        "hand on the stop", key="safe_touch")
            st.button("Touch on the robot", type="primary", width="stretch", disabled=not ss.get("safe_touch"),
                      on_click=_eraser_calib_start if ss.touch_tool == "eraser" else _pen_calib_start, args=(ss,),
                      help="Yash's scripts, as on the command line: eraser calibration/tcp_calibration_duster.py, "
                           "pen calibration/tcp_calibration.py (speed, contact and stop force from Settings).")
        last = calibration.CONFIG.with_name(CALIB_OUT[ss.touch_tool])
        if last.exists():
            try:
                last_stamp = (yaml.safe_load(last.read_text()) or {}).get("stamp", "?")
            except Exception:
                last_stamp = None
            if last_stamp:
                st.button(f"Load the last {ss.touch_tool} calibration ({last_stamp})",
                          on_click=_load_last_eraser_calib, args=(ss, ss.touch_tool), width="stretch",
                          help=f"The result of the last 'Touch on the robot' with the {ss.touch_tool} (Yash's script), "
                               "without touching again. Then: Use the touched plane.")
        rep = ss.get("touch_report")
        if rep:
            rows = [f"{n}: " + ("no contact" if h is None else f"{h:+.2f} mm above the camera plane")
                    + f", max {fm:.1f} N" for n, h, fm in zip(rep["names"], rep["heights"], rep["fmax"])]
            st.caption(f"Last touch ({rep.get('tool', 'pen')}, {rep['backend']}):  \n" + "  \n".join(rows))
            if rep["ok"]:
                st.markdown(f"Touched plane: **{rep['offset']:+.2f} mm** above the camera plane, tilted "
                            f"**{rep['tilt']:.2f}°** to it, contacts within {max(map(abs, rep['residuals'])):.2f} mm "
                            "of it.")
                st.button("Use the touched plane for " + ("erasing" if rep.get("tool") == "eraser" else "drawing"),
                          on_click=_touch_apply, args=(ss,), width="stretch", type="primary")
            else:
                st.warning(f"Fewer than 3 contacts: no plane. Check the {rep.get('tool', 'pen')} is in the gripper "
                           "and the camera calibration is plausible.")
        if calibration.CONFIG.exists():
            data = yaml.safe_load(calibration.CONFIG.read_text())
            for tool, key, use in (("pen", "touch", "Drawing"), ("eraser", "touch_eraser", "Erasing")):
                c1, c2 = st.columns([3, 1], vertical_alignment="center")
                if key in data:
                    tc = data[key]
                    c1.caption(f"{use}: touched plane ({tc['method']}), {tc['offset_to_camera_plane_mm']:+.2f} mm / "
                               f"{tc['tilt_to_camera_plane_deg']:.2f}° against the camera plane.")
                    c2.button("Undo", on_click=_touch_undo, args=(ss, tool), width="stretch",
                              key=f"touch_undo_{tool}")
                else:
                    c1.caption(f"{use}: " + ("the camera plane." if tool == "pen" else
                                             "the drawing plane (no eraser touch yet)."))
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.caption("Team standard: " + (f"saved {data['standard_saved_at']} (this calibration)."
                                            if data.get("standard_saved_at") else "not this calibration.")
                       + " Saving makes this PC's calibration (board, touched planes, eraser length) the one every "
                         "checkout starts with: then commit and push erasebot/config/board_calibration.yaml.")
            c2.button("Save as team standard", on_click=_save_standard, args=(ss,), width="stretch",
                      key="save_standard")
    widgets.run_panel(st, on_finish=_touch_finished(ss))


# ---------- calibration check: a square above the board (Yash's handoff, item 6) ----------
CHECK_SQUARE_MM = 100.0
CHECK_HEIGHT_MM = 50.0


def check_square(board) -> list[tuple[float, float]]:
    """A closed 100 mm square around the board centre, moved towards the robot if the centre is out of reach."""
    import numpy as np
    from ..board import reach_circle, unreachable
    c = np.array([board.width_mm / 2, board.height_mm / 2])
    rc = reach_circle(board)
    h = CHECK_SQUARE_MM / 2
    corners = lambda c: [(c[0] - h, c[1] - h), (c[0] + h, c[1] - h), (c[0] + h, c[1] + h), (c[0] - h, c[1] + h)]  # noqa: E731
    if rc is not None:
        target = np.array(rc[:2])
        for _ in range(60):                               # step towards the robot until all corners are reachable
            if not any(unreachable(board, *p) for p in corners(c)):
                break
            d = target - c
            c = c + d / (np.linalg.norm(d) or 1) * 10.0
    pts = corners(c)
    return pts + [pts[0]]


def _check_square(ss, real: bool):
    from ..contracts import JobSettings
    from ..drawing.strokes import Stroke, StrokeList
    from .drawing_page import station_settings
    from . import widgets
    backend = "real" if real else ss.sim_backend
    board = state.board(ss)
    settings = JobSettings(backend=backend, tool="pen", pen=ss.pen, force_n=0.0, speed_mm_s=float(ss.pen_speed),
                           travel_mm_s=float(ss.travel_speed), lift_mm=float(ss.lift_mm), robot_ip=ss.robot_ip,
                           extra={"dry_run": True, "dry_height": CHECK_HEIGHT_MM / 1000, "station": station_settings(ss),
                                  "sim_speed": float(ss.sim_speed), "sim_fps": int(ss.sim_fps),
                                  "sim_view": ss.sim_display in ("app", "both"),
                                  "sim_window": ss.sim_display in ("window", "both"),
                                  **state.real_controller(ss)})
    square = StrokeList(board.width_mm, board.height_mm, None, [Stroke(points=check_square(board), tool="pen")])
    widgets.start_job(ss, square, settings, "Calibration check" + (" (robot)" if real else " (simulation)"))
