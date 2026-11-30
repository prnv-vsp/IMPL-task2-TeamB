"""Erase mode: see the board through the camera, find the ink, plan the eraser path, erase, check.

Steps: 1 Look (camera -> ink on the board -> grid), 2 Plan (eraser path), 3 Erase (runner), 4 Check (look again,
compare). The board view shows the rectified photo, the detected ink in the drawing style, the grid cells and the
path, with a faint mm grid on top.
"""
from __future__ import annotations

from .. import pipeline, services
from ..contracts import JobSettings
from ..drawing.strokes import ERASER_COLOR, PENS
from ..vision import render
from ..vision.rectify import annotate, detect_markers, layout_problem, rectify
from . import state, widgets

LAYERS = ["Photo", "Ink", "Cells", "Path"]


# ---------- actions (button callbacks) ----------
def _look(ss, store="erase_before"):
    board = state.board(ss)
    try:
        frame = services.frame(ss.camera_source, board, max_age_s=0.0)
        if frame is None:
            raise pipeline.PipelineError("The camera returned no image.")
        result = pipeline.analyse(frame, board, services.detector(ss.get("detector_name", "fake")),
                                  _compressor(ss),
                                  float(ss.eraser_mm), float(ss.px_per_mm))
    except (pipeline.PipelineError, services.NotAvailable) as exc:
        ss.msg = ("error", str(exc))
        return None
    ss[store] = result
    state.log(ss, f"Looked at the board: {result.cells} cells with ink, {result.ink_fraction:.1%} of the board")
    return result


def _compressor(ss):
    c = services.compressor(ss.get("compressor_name", "fake"))
    if hasattr(c, "pad_mm"):                               # Erase mode: "Pad the ink"
        c.pad_mm = float(ss.erase_pad_mm) if ss.get("erase_pad", True) else 0.0
    return c


def _look_and_plan(ss):
    ss.erase_after = None
    ss.erase_path = None
    result = _look(ss)
    if result is not None:
        _plan(ss)


def _plan(ss):
    before = ss.get("erase_before")
    if before is None:
        ss.msg = ("warning", "Look at the board first.")
        return
    try:
        planner = services.planner(ss.get("planner_name", "fake"))
        if hasattr(planner, "motion"):                    # durations with the speeds set here
            planner.motion = {"speed_mm_s": float(ss.erase_speed), "travel_mm_s": float(ss.travel_speed),
                              "lift_mm": float(ss.lift_mm)}
        path = pipeline.plan(before, state.board(ss), planner, float(ss.eraser_mm))
        ss.erase_plan_note = getattr(planner, "note", "")
    except Exception as exc:
        ss.msg = ("error", f"Planning failed: {exc}")
        return
    ss.erase_path = path
    state.log(ss, f"Planned {len(path.strokes)} eraser strokes, {path.length / 1000:.2f} m"
                  + (f" · {ss.erase_plan_note}" if ss.get("erase_plan_note") else ""))
    if not path.strokes:
        ss.msg = ("success", "Nothing to erase: the board is clean.")


def _check(ss):
    after = _look(ss, "erase_after")
    before = ss.get("erase_before")
    if after is None or before is None:
        return
    rest = pipeline.residual(before, after)
    ss.erase_rest = rest
    if rest == 0:
        ss.msg = ("success", "Clean: no ink left where there was ink before.")
    else:
        ss.msg = ("warning", f"{rest:.0%} of the inked cells still show ink. Use Erase the rest.")
    state.log(ss, f"Check: {rest:.0%} of the inked cells left")


def _erase_rest(ss):
    """Next round: the last check becomes the new starting point."""
    if ss.get("erase_after") is None:
        return
    ss.erase_before, ss.erase_after = ss.erase_after, None
    ss.erase_round = ss.get("erase_round", 1) + 1
    _plan(ss)


def _erase_settings(ss, backend: str) -> JobSettings:
    from .drawing_page import station_settings
    return JobSettings(backend=backend, tool="eraser", force_n=float(ss.erase_force),
                       speed_mm_s=float(ss.erase_speed), travel_mm_s=float(ss.travel_speed), lift_mm=float(ss.lift_mm),
                       robot_ip=ss.robot_ip,
                       extra={"eraser_width_mm": float(ss.eraser_mm), "station": station_settings(ss),
                              "home_after": bool(ss.erase_home_after) or bool(ss.get("erase_loop")),
                              "sim_speed": float(ss.sim_speed), "sim_fps": int(ss.sim_fps),
                              "dry_run": bool(ss.dry_run), "dry_height": float(ss.dry_height_mm) / 1000,
                              **state.real_controller(ss),
                              "sim_view": ss.sim_display in ("app", "both"), "sim_window": ss.sim_display in ("window", "both")})


def _start_erase(ss, backend: str):
    """3 · Erase: a fresh start (round 1 of the loop)."""
    ss.erase_loop_prev_cells = None
    ss.erase_round = 1
    path = ss.get("erase_path")
    widgets.start_job(ss, path, _erase_settings(ss, backend),
                      "Erase (robot)" if backend == "real" else "Erase (simulation)")


def _after_run(ss):
    def done(status):
        if status.state != "done" or not ss.get("run_name", "").startswith("Erase"):
            if ss.get("erase_loop") and ss.get("run_name", "").startswith("Erase (robot"):
                state.log(ss, f"Erase loop ended: the run {status.state}")
            return
        if ss.get("run_backend") == "real":
            import time
            time.sleep(0.5)                       # the arm has just stopped at the home pose: a still photo
        _check(ss)                                # check right away
        if ss.get("erase_loop") and ss.get("run_backend") == "real":
            _next_round(ss)
    return done


def _next_round(ss):
    """Erase loop: after a run on the robot (it went home), the check photo decides: clean -> done; ink left ->
    re-plan the rest and start the next run, at most `Rounds at most`, and only while a round still removes ink."""
    after, rest, rnd = ss.get("erase_after"), ss.get("erase_rest"), ss.get("erase_round", 1)
    if after is None:
        state.log(ss, "Erase loop stopped: no check photo")
        return
    if rest == 0 or after.cells == 0:
        ss.msg = ("success", f"Clean after {rnd} round(s).")
        state.log(ss, f"Erase loop: clean after {rnd} round(s)")
        return
    if rnd >= int(ss.max_rounds):
        ss.msg = ("warning", f"Still {rest:.0%} of the ink cells after {rnd} rounds (Rounds at most): stopped.")
        state.log(ss, f"Erase loop: {rest:.0%} left after {rnd} rounds, the limit")
        return
    prev = ss.get("erase_loop_prev_cells")
    if prev is not None and after.cells >= prev:
        ss.msg = ("warning", f"Round {rnd} removed nothing more ({after.cells} cells with ink): stopped. Check the "
                             "force (Erase -> Force) and the eraser plane.")
        state.log(ss, f"Erase loop: no progress in round {rnd} ({after.cells} cells), stopped")
        return
    ss.erase_loop_prev_cells = after.cells
    _erase_rest(ss)                                        # the check photo becomes the start; round + 1; plan
    path = ss.get("erase_path")
    if path is None or not path.strokes:
        state.log(ss, "Erase loop: nothing left to plan")
        return
    state.log(ss, f"Erase loop: round {ss.erase_round}, {after.cells} cells with ink left, {len(path.strokes)} strokes")
    widgets.start_job(ss, path, _erase_settings(ss, "real"), f"Erase (robot), round {ss.erase_round}")


# ---------- page ----------
def _sidebar(st):
    ss = st.session_state
    with st.sidebar:
        st.subheader("Eraser")
        st.number_input("Wiped width (mm)", 10.0, 80.0, step=1.0, key="eraser_mm",
                        help="Width of the trace the eraser really cleans (less than the pad). "
                             "Grid cells are sized so their diagonal is a bit below this.")
        c1, c2 = st.columns(2)
        c1.number_input("Force (N)", 1.0, 18.0, step=1.0, key="erase_force",
                        help="How hard the eraser presses on the board while wiping. Position control (default): "
                             "the robot presses the pad deeper or lifts it to keep this force. Impedance control: "
                             "the push force. Keep it at least 2 N below the force stop (Robot mode, 20 N).")
        c2.number_input("Speed (mm/s)", 10.0, 200.0, step=5.0, key="erase_speed")
        st.toggle("Back to the home pose afterwards", key="erase_home_after",
                  help="After a finished erase run on the robot, the arm goes back to the home pose (Robot mode -> "
                       "Home pose), where the camera sees the board for the check photo.")
        c1, c2 = st.columns([1.2, 1], vertical_alignment="bottom")
        c1.checkbox("Pad the ink", key="erase_pad",
                    help="Grow the ink found by a small margin before the cells are made: ink at the edge of a cell "
                         "also marks the cell next to it, so the eraser goes over it too. Applies at the next look.")
        c2.number_input("Padding (mm)", 1.0, 20.0, step=1.0, key="erase_pad_mm", disabled=not ss.get("erase_pad", True))
        st.number_input("Rounds at most", 1, 10, step=1, key="max_rounds",
                        help="How often Erase the rest is offered before giving up.")
        st.toggle("Live camera", key="live_cam")
        with st.expander("Developer: team parts"):
            st.number_input("Board raster (px/mm)", 0.5, 5.0, step=0.5, key="px_per_mm",
                            help="Resolution of the rectified board image.")
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Ink", list(services.DETECTORS), key="detector_name",
                         help="Ink detector. zhenghao: dark against the local board brightness (Zhenghao).")
            c2.selectbox("Grid", list(services.COMPRESSORS), key="compressor_name",
                         help="Grid compression. zhenghao: the ink's bounding box tiled with eraser cells "
                              "(eraser width - 2 x 5 mm margin).")
            c3.selectbox("Planner", list(services.PLANNERS), key="planner_name",
                         help="Eraser path. auto: the faster of the row sweeps and Kai's order (duration of the real motion plan). zhenghao rows: one wipe per row with ink. kai: Kai's shortest order through the cells.")


def _cam_every(ss):
    """Refresh of the live camera views: slow (2 s) while a job runs, so the job panel (force chart) stays live:
    all fragments of a page share one thread and the camera views (marker search, rectifying) are heavy."""
    if not ss.get("live_cam", True):
        return None
    if (widgets.current_status(ss) or widgets._Idle).running:
        return 2.0
    return 1.0 / max(1, int(ss.get("cam_fps", 5)))


def _uri_cached(ss, key, make):
    """A layer's data URI, encoded once per image (the board view re-sends it every 0.4 s while a job runs)."""
    cache = ss.setdefault("_uri_cache", {})
    if key not in cache:
        if len(cache) > 6:
            cache.clear()
        cache[key] = make()
    return cache[key]


def _camera_card(st, board):
    ss = st.session_state

    @st.fragment(run_every=_cam_every(ss))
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
                 caption=f"{frame.source or services.CAMERAS.get(ss.camera_source)} · "
                         f"{len(markers)}/4 board markers")
        problem = layout_problem(markers)
        if problem:
            st.error(problem)
    live()


def _rectified_live(st, board, analysed: bool):
    """The camera image rectified onto the board, now (like Board mode's camera check)."""
    ss = st.session_state

    @st.fragment(run_every=_cam_every(ss))
    def live():
        try:
            frame = services.frame(ss.camera_source, board)
        except services.NotAvailable as exc:
            st.caption(str(exc))
            return
        if frame is None:
            st.caption("No image.")
            return
        markers = detect_markers(frame.image)
        if layout_problem(markers):
            st.caption("Markers not in the agreed layout: see the camera view.")
            return
        view = rectify(frame, board, px_per_mm=1.0)
        if view is None:
            st.caption("Need at least 2 board markers in view to rectify.")
            return
        st.image(render.image_to_jpeg_bytes(view.image), width="stretch",
                 caption="Live" + (" (the ink, cells and path below are from the last look)" if analysed
                                   else " · click Look at the board to find the ink"))
    live()


def page(st):
    ss = st.session_state
    board = state.board(ss)
    _sidebar(st)
    state.message(st)

    before, after, path = ss.get("erase_before"), ss.get("erase_after"), ss.get("erase_path")
    shown = after or before                    # the newest look at the board

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("**Camera**")
        _camera_card(st, board)
    with right, st.container(border=True):
        c1, c2 = st.columns([2, 1], vertical_alignment="center")
        c1.markdown("**Board, rectified**")
        live = shown is None or c2.toggle("Live", key="rect_live",
                                          help="Off: the image of the last Look at the board, which the ink, cells "
                                               "and path below come from. On: the camera now.")
        if live:
            _rectified_live(st, board, analysed=shown is not None)
        else:
            found = shown.view.markers_found
            st.image(shown.view.image, width="stretch",
                     caption=f"Last look · markers {', '.join(map(str, found)) or 'given'} · "
                             f"{shown.view.px_per_mm:g} px/mm · taken {_age(shown.frame.stamp)}")

    # ---------- steps ----------
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
        c1.button("1 · Look at the board", on_click=_look_and_plan, args=(ss,), type="primary",
                  width="stretch", help="Take a camera image, find the ink, plan the eraser path.")
        c2.button("2 · Plan again", on_click=_plan, args=(ss,), disabled=before is None, width="stretch",
                  help="New path from the same image, e.g. after changing the eraser width.")
        c3.button("4 · Check", on_click=_check, args=(ss,), disabled=before is None, width="stretch",
                  help="Look again and compare with the image before erasing.")
        rounds_left = ss.get("erase_round", 1) < ss.max_rounds
        c4.button("Erase the rest", on_click=_erase_rest, args=(ss,), width="stretch",
                  disabled=after is None or not ss.get("erase_rest") or not rounds_left,
                  help="Plan a new path over the ink that is still there.")
        has_path = bool(path and path.strokes)
        if ss.dry_run:
            st.markdown(f":orange[DRY RUN: the eraser path {ss.dry_height_mm:g} mm above the board, no contact "
                        "(Robot mode)]")
        e1, e2 = st.columns([1, 1.3], vertical_alignment="bottom")
        e1.button("3 · Simulate", on_click=widgets.start_job, disabled=not has_path, width="stretch",
                  args=(ss, path, _erase_settings(ss, ss.sim_backend), "Erase (simulation)"),
                  help=f"Wipes in the {services.BACKENDS[ss.sim_backend]} (set in Robot mode), then checks.")
        with e2:
            st.checkbox("Area clear, hand on the external stop", key="safe_erase")
            st.checkbox(f"Repeat until clean (at most {int(ss.max_rounds)} rounds)", key="erase_loop",
                        help="After each run the arm goes home, takes a photo and, if ink is left, re-plans and "
                             "erases the rest by itself. Stops when clean, after 'Rounds at most', when a round "
                             "removes nothing more, or on Stop.")
            st.button("3 · Erase on the robot", type="primary", on_click=_start_erase,
                      disabled=not has_path or not ss.get("safe_erase"), width="stretch", args=(ss, "real"))
    widgets.run_panel(st, on_finish=_after_run(ss))

    # ---------- board ----------
    st.pills("Layers", LAYERS, key="erase_layers", selection_mode="multi", label_visibility="collapsed")
    st.caption("What to erase: all ink found. Choosing single drawings on the board comes later."
               + (f"  \nPath: {ss.erase_plan_note}" if ss.get("erase_plan_note") and path is not None else ""))
    _board_card(st, board, shown, path)
    _metrics(st, before, after, path)
    with st.expander("Log"):
        st.code("\n".join(ss.log[:200]) or "Nothing yet.", language=None)


def _board_card(st, board, shown, path):
    ss = st.session_state
    running = (widgets.current_status(ss) or widgets._Idle).running

    @st.fragment(run_every=0.4 if running else None)
    def live():
        on = set(ss.get("erase_layers") or [])
        layers = {}
        if shown is not None:
            if "Photo" in on:
                layers["photo"] = {"uri": _uri_cached(ss, f"photo{shown.frame.stamp}",
                                                      lambda: render.image_to_png_data_uri(shown.view.image,
                                                                                           max_px=1400)),
                                   "key": f"photo{shown.frame.stamp}", "opacity": 0.55 if "Ink" in on else 1.0}
            if "Ink" in on and shown.view.mask is not None:
                layers["ink"] = {"uri": _uri_cached(ss, f"ink{shown.frame.stamp}{ss.pen}",
                                                    lambda: render.mask_to_png_data_uri(shown.view.mask, PENS[ss.pen])),
                                 "key": f"ink{shown.frame.stamp}"}
            if "Cells" in on:
                layers["cells"] = render.grid_rects(shown.grid)
        if path is not None and "Path" in on:
            layers["erase"] = {"width": float(ss.eraser_mm),
                               "paths": [[[round(x, 1), round(y, 1)] for x, y in s.points] for s in path.strokes]}
        tool = widgets.tool_layer(ss)
        if tool:
            layers["tool"] = tool
        widgets.board_view(board, key="erase_board", view="erase", layers=layers)
    live()


def _metrics(st, before, after, path):
    ss = st.session_state
    cols = st.columns(5)
    cols[0].metric("Ink on the board", f"{before.ink_fraction:.1%}" if before else "–")
    cols[1].metric("Cells to wipe", before.cells if before else "–",
                   help=f"Cell edge {before.grid.cell_mm:.1f} mm" if before else None)
    cols[2].metric("Eraser path", f"{path.length / 1000:.2f} m" if path else "–")
    est = (path.length / ss.erase_speed + len(path.strokes) * 2) if path and path.strokes else None
    cols[3].metric("Estimate", f"{int(est // 60)}:{int(round(est % 60)):02d} min" if est else "–")
    rest = ss.get("erase_rest")
    cols[4].metric("Left after check", f"{rest:.0%}" if after is not None and rest is not None else "–",
                   help=f"Round {ss.get('erase_round', 1)} of at most {ss.max_rounds}")


def _age(stamp: float) -> str:
    import time
    s = max(0, int(time.time() - stamp))
    return f"{s} s ago" if s < 120 else time.strftime("%H:%M:%S", time.localtime(stamp))
