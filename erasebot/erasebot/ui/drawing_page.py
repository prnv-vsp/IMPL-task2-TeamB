"""Drawing mode: load an SVG, place it on the board, run it with the pen (ported from DrawBot Studio)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .. import drawing as backend
from .. import services
from ..contracts import JobSettings
from ..drawing.strokes import PENS, Placement, Stroke, StrokeList
from ..drawing.svg_pipeline import FILL_OUTLINE_WARNING
from . import state, widgets

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "svg"
SAMPLES = {                                          # label -> (file, preferred width in mm)
    "IMPL lettering": ("impl.svg", 300.0),
    "Circle, 100 mm": ("circle-100mm.svg", 100.0),
    "Filled circle, 100 mm": ("circle-100mm-filled.svg", 100.0),
    "IMPL heart": ("impl-heart.svg", 150.0),
    "Robot face": ("robot-face.svg", 140.0),
}
FILL_DEFAULTS = backend.FillSettings()


def _defaults(ss):
    for k, v in {"fill_pen": FILL_DEFAULTS.pen_width_mm, "fill_spacing": FILL_DEFAULTS.hatch_spacing_mm,
                 "fill_min_seg": FILL_DEFAULTS.min_segment_mm, "fill_min_spacing": FILL_DEFAULTS.min_spacing_mm,
                 "fill_mode": FILL_DEFAULTS.mode}.items():
        ss.setdefault(k, v)
        ss[k] = ss[k]          # keeps the values while the fill settings are hidden
    if ss.pen not in PENS:
        ss.pen = next(iter(PENS))


# ---------- placement helpers (top-left origin, y down, mm) ----------
def _clamp(ss, p: dict) -> dict:
    W, H, ar = ss.board_w, ss.board_h, ss.aspect
    p["w"] = min(max(p["w"], 5.0), W, H / ar)
    p["x"] = min(max(p["x"], 0.0), W - p["w"])
    p["y"] = min(max(p["y"], 0.0), H - p["w"] * ar)
    return p


def _centered(ss, w: float) -> dict:
    return _clamp(ss, {"x": (ss.board_w - w) / 2, "y": (ss.board_h - w * ss.aspect) / 2, "w": w})


def _fit_width(ss) -> float:
    m = ss.margin
    return max(5.0, min(ss.board_w - 2 * m, (ss.board_h - 2 * m) / ss.aspect))


def _default_place(ss, pref: float | None) -> dict:
    fw = _fit_width(ss)
    return _centered(ss, pref if pref and pref <= fw else fw * 0.6)


def _do_center(ss):
    ss.place = _centered(ss, ss.place["w"])


def _do_fit(ss):
    ss.place = _centered(ss, _fit_width(ss))


def _do_reset(ss):
    ss.place = _default_place(ss, ss.get("pref_width"))


def _on_number(ss, field: str):
    p, ar, v = ss.place, ss.aspect, ss["in_" + field]
    if v is None:
        return
    if field in ("x", "y"):
        p[field] = v
    else:
        w = v if field == "w" else v / ar
        cx, cy = p["x"] + p["w"] / 2, p["y"] + p["w"] * ar / 2
        p.update(w=w, x=cx - w / 2, y=cy - w * ar / 2)
    _clamp(ss, p)


def _on_svg_upload(ss):
    """Keep the uploaded file in session state: the uploader is empty again after a mode switch."""
    up = ss.get("svg_upload")
    ss.svg_file = (up.name, up.getvalue()) if up is not None else None


def _drop_svg_upload(ss):
    ss.svg_file = None


def _metrics(strokes: list[Stroke], speed: float, travel_speed: float, lift_mm: float) -> dict:
    ink = sum(s.length() for s in strokes)
    travel, pos = 0.0, (0.0, 0.0)
    for s in strokes:
        travel += math.dist(pos, s.points[0])
        pos = s.points[-1]
    if strokes:
        travel += math.dist(pos, (0.0, 0.0))
    # Rough: constant speeds, plus tool down and up for each stroke at the travel speed.
    time_s = ink / speed + travel / travel_speed + len(strokes) * 2 * lift_mm / travel_speed * 3
    return {"ink": ink, "travel": travel, "points": sum(len(s.points) for s in strokes),
            "pens": len({s.marker for s in strokes}), "time": time_s}


def page(st, cache_parse, cache_sample):
    ss = st.session_state
    _defaults(ss)
    board = state.board(ss)

    # ---------- sidebar: 1 drawing ----------
    with st.sidebar:
        st.subheader("1 · Drawing")
        st.file_uploader("Choose an SVG", type=["svg"], key="svg_upload", on_change=_on_svg_upload, args=(ss,))
        upload = ss.get("svg_file")
        if upload and ss.get("svg_upload") is None:
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.caption(f"Using {upload[0]}")
            c2.button("Remove", on_click=_drop_svg_upload, args=(ss,), width="stretch")
        sample_label = st.selectbox("or load a sample", list(SAMPLES), key="sample", disabled=bool(upload))

    if upload:
        name, data = upload
        pref = None
    else:
        fname, pref = SAMPLES[sample_label]
        path = (SAMPLE_DIR / fname).resolve()
        data, name = path.read_bytes(), path.name

    key = hashlib.sha1(data).hexdigest()
    try:
        drawing = cache_parse(key, data)
    except backend.SvgError as e:
        st.sidebar.error(str(e))
        st.error(f"{name}: {e}")
        return

    if ss.svg_key != key:                                 # a new drawing: start fresh
        ss.svg_key, ss.aspect, ss.pref_width = key, drawing.aspect, pref
        ss.place = _default_place(ss, pref)
        state.log(ss, f"Loaded {name}")

    moved = ss.get("board")                                # a drag on the board from the last run
    if moved and moved.get("nonce") != ss.last_nonce:
        ss.last_nonce = moved["nonce"]
        ss.place = _clamp(ss, {"x": moved["x"], "y": moved["y"], "w": moved["width"]})
        state.log(ss, f"Placed at x {ss.place['x']:.1f}, y {ss.place['y']:.1f}, width {ss.place['w']:.1f} mm")
    ss.place = _clamp(ss, ss.place)
    p = ss.place

    fill = (ss.fill_pen, ss.fill_spacing, ss.fill_min_seg, ss.fill_min_spacing, ss.fill_mode) if ss.fill_on else None
    fill_error = None
    try:
        try:
            strokes = cache_sample(drawing, key, p["x"], p["y"], p["w"], ss.spacing, ss.optimize, fill)
        except backend.SvgError as e:
            if fill is None:
                raise
            fill, fill_error = None, str(e)     # a hatching problem must not hide the toggle that turns it off
            strokes = cache_sample(drawing, key, p["x"], p["y"], p["w"], ss.spacing, ss.optimize, None)
    except backend.SvgError as e:
        st.error(f"{name}: {e}")
        return

    several = len(PENS) > 1

    def pen_of(s: Stroke) -> str:
        return s.marker if several and ss.keep_colors else ss.pen

    # ---------- sidebar: 2 pen, fill, settings, checks ----------
    with st.sidebar:
        st.caption(f"{name} · {drawing.bbox[2]:.1f} × {drawing.bbox[3]:.1f} SVG units")
        st.subheader("2 · Pen")
        if several:
            st.toggle("Keep SVG colours", key="keep_colors",
                      help="Match each colour in the file to the closest pen in the pen holder.")
        st.selectbox("Pen", list(PENS), key="pen", disabled=several and ss.keep_colors,
                     help="Pens available in the pen holder. Add more in erasebot/drawing/strokes.py (PENS).")
        if not several:
            st.caption("One pen: the whole drawing uses it, whatever colours the SVG has.")

        st.subheader("3 · Fill")
        st.toggle("Hatch filled areas", key="fill_on",
                  help="Replace each filled area with pen strokes. The hatches show in the Robot path view.")
        if fill_error:
            st.error(f"Hatching failed, outlines only: {fill_error}")
        if ss.fill_on:
            with st.expander("Fill settings (measure on the real pen)", expanded=True):
                c1, c2 = st.columns(2)
                c1.number_input("Pen width (mm)", 0.1, 10.0, step=0.1, key="fill_pen",
                                help="Line width the pen leaves. Hatches stay this far inside the outline.")
                c2.number_input("Hatch spacing (mm)", 0.1, 50.0, step=0.1, key="fill_spacing")
                c1.number_input("Min segment (mm)", 0.0, 200.0, step=1.0, key="fill_min_seg",
                                help="Hatch strokes shorter than this are not drawn.")
                c2.number_input("Min spacing (mm)", 0.1, 50.0, step=0.1, key="fill_min_spacing",
                                help="The spacing used is never below this or the pen width.")
                st.radio("Fill type", ["linear", "contour"], key="fill_mode", horizontal=True,
                         format_func=str.capitalize, help="Parallel lines, or rings that follow the outline.")

        with st.expander("Drawing settings"):
            st.number_input("Curve sampling (mm)", 0.5, 20.0, step=0.5, key="spacing",
                            help="Upper limit before simplification. Curves keep only the points they need, within 0.2 mm.")
            st.checkbox("Optimize stroke order (shorter pen-up travel)", key="optimize")

    h = p["w"] * ss.aspect
    m = ss.margin
    in_margin = p["x"] < m or p["y"] < m or p["x"] + p["w"] > ss.board_w - m or p["y"] + h > ss.board_h - m
    with st.sidebar:
        st.subheader("Checks")
        shown = [w for w in drawing.warnings if not (fill and w == FILL_OUTLINE_WARNING)]
        for w in shown:
            st.warning(w)
        if in_margin:
            st.warning(f"The drawing reaches into the {m:.0f} mm edge margin (markers and board edge).")
        if not board.calibrated:
            st.info("Board not calibrated: the size is entered by hand (Board mode).")
        else:
            from ..board import REACH_M, unreachable
            far = [(x, y) for s in strokes for x, y in s.points[::3] if unreachable(board, x, y)]
            if far:
                st.warning(f"Part of the drawing is out of the robot's reach (shaded on the board, more than "
                           f"{REACH_M * 1000:.0f} mm from the base). Move it towards the robot.")
        if not strokes:
            st.warning("Nothing to draw: no visible strokes found.")
        if not shown and not in_margin and strokes:
            st.success(f"Ready: {len(strokes)} stroke{'s' * (len(strokes) != 1)} inside the safe area of the "
                       f"{ss.board_w:.0f} × {ss.board_h:.0f} mm board.")

    # ---------- main: board ----------
    state.message(st)
    c1, c2 = st.columns([1, 1], vertical_alignment="center")
    c1.segmented_control("View", ["Artwork", "Robot path"], key="view", label_visibility="collapsed")
    with c2:
        b1, b2, b3 = st.columns(3)
        b1.button("Center", on_click=_do_center, args=(ss,), width="stretch")
        b2.button("Fit to board", on_click=_do_fit, args=(ss,), width="stretch")
        b3.button("Reset", on_click=_do_reset, args=(ss,), width="stretch")

    recolor: dict[str, str] = {}
    for s in strokes:
        recolor.setdefault(s.source.split(".")[0], PENS[pen_of(s)])

    # Hatches join the artwork in SVG units, at the real pen width. They only change with size and settings.
    art = {"markup": drawing.markup, "bbox": list(drawing.bbox), "key": key}
    hatches = [s for s in strokes if s.source.startswith("fill-")]
    if hatches:
        bx, by, bw, _ = drawing.bbox
        k = bw / p["w"]
        svg_xy = lambda q: f"{bx + (q[0] - p['x']) * k:.3f},{by + (q[1] - p['y']) * k:.3f}"
        lines = "".join(
            f'<path data-sid="{s.source.split(".")[0]}" d="M{" L".join(map(svg_xy, s.points))}" stroke="{s.svg_color}" '
            f'stroke-width="{ss.fill_pen * k:.4g}" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
            for s in hatches)
        head, _, tail = drawing.markup.rpartition("</svg>")
        art = {**art, "markup": head + lines + "</svg>" + tail, "key": f"{key}|{fill}|{p['w']:.3f}"}

    widgets.board_view(
        board, key="board", view="path" if ss.view == "Robot path" else "art",
        place={"x": p["x"], "y": p["y"], "width": p["w"]}, aspect=ss.aspect, art=art,
        strokes=[{"p": [[round(x, 2), round(y, 2)] for x, y in s.points], "c": PENS[pen_of(s)]} for s in strokes],
        recolor=recolor)

    for f, v in (("x", p["x"]), ("y", p["y"]), ("w", p["w"]), ("h", h)):
        ss["in_" + f] = round(v, 1)        # synced with the board, written before the widgets exist in this run
    c = st.columns(4)
    c[0].number_input("x, left edge (mm)", step=0.5, key="in_x", format="%.1f", on_change=_on_number, args=(ss, "x"))
    c[1].number_input("y, top edge (mm)", step=0.5, key="in_y", format="%.1f", on_change=_on_number, args=(ss, "y"))
    c[2].number_input("Width (mm)", step=0.5, min_value=0.0, key="in_w", format="%.1f", on_change=_on_number,
                      args=(ss, "w"))
    c[3].number_input("Height (mm)", step=0.5, min_value=0.0, key="in_h", format="%.1f", on_change=_on_number,
                      args=(ss, "h"))
    st.caption("Board coordinates match SVG: origin at the top-left marker, x to the right, y down. "
               "Drag the drawing to move it, drag a corner to scale it. Aspect ratio stays locked.")

    final = [Stroke(points=s.points, svg_color=s.svg_color, marker=pen_of(s), source=s.source, tool="pen")
             for s in strokes]
    if several:
        final = backend.group_by_marker(final, ss.optimize)     # one block per pen: each pen is picked once
    stroke_list = StrokeList(ss.board_w, ss.board_h, Placement(p["x"], p["y"], p["w"], h), final)

    mt = _metrics(final, ss.pen_speed, ss.travel_speed, ss.lift_mm)
    cols = st.columns(4)
    cols[0].metric("Strokes", len(final))
    cols[1].metric("Ink", f"{mt['ink'] / 1000:.2f} m" if mt["ink"] >= 1000 else f"{mt['ink']:.0f} mm")
    cols[2].metric("Pen-up travel", f"{mt['travel'] / 1000:.2f} m" if mt["travel"] >= 1000 else f"{mt['travel']:.0f} mm")
    cols[3].metric("Estimate", f"{int(mt['time'] // 60)}:{int(round(mt['time'] % 60)):02d} min")

    # ---------- actions ----------
    _actions(st, stroke_list)

    with st.expander("Details: stroke data and log"):
        preview = stroke_list.to_dict()
        for s in preview["strokes"]:
            n = len(s["points"])
            s["n_points"] = n
            if n > 4:
                s["points"] = s["points"][:3] + ["…"] + s["points"][-1:]
        st.code(json.dumps(preview, indent=1)[:20000], language="json")
        st.download_button("Download strokes (JSON)", stroke_list.to_json(), file_name="strokes.json",
                           mime="application/json")
        st.code("\n".join(ss.log[:200]) or "Nothing yet.", language=None)


def pen_settings(ss, backend_name: str) -> JobSettings:
    return JobSettings(backend=backend_name, tool="pen", pen=ss.pen, force_n=float(ss.pen_force),
                       speed_mm_s=float(ss.pen_speed), travel_mm_s=float(ss.travel_speed), lift_mm=float(ss.lift_mm),
                       robot_ip=ss.robot_ip, extra={"station": station_settings(ss), "sim_speed": float(ss.sim_speed),
                                                 "dry_run": bool(ss.dry_run), "dry_height": float(ss.dry_height_mm) / 1000,
                              "real_gain_scale": float(ss.real_gain_scale), "real_ki": float(ss.real_ki),
                              "real_speed_scale": float(ss.real_speed_scale),
                                                 "sim_fps": int(ss.sim_fps), "sim_view": ss.sim_display in ("app", "both"), "sim_window": ss.sim_display in ("window", "both")})


def station_settings(ss) -> dict:
    return {"held_tool": ss.held_tool, "adapter_mm": ss.adapter_mm, "grasp_force_n": ss.grasp_force,
            "grasp_speed_m_s": ss.grasp_speed, "approach_mm": ss.approach_mm,
            "slots": {i: ss[f"slot_{i}"] for i in range(1, 5)}, "stand_slots": ss.stand_slots, "eraser_pose": ss.eraser_pose,
            "pen_marker": {"id": int(ss.pen_marker_id), "size_mm": float(ss.pen_marker_mm),
                           "grasp_below_mm": float(ss.pen_grasp_below_mm)},
            "eraser_marker": {"id": int(ss.eraser_marker_id), "size_mm": float(ss.eraser_marker_mm),
                              "grasp_below_mm": float(ss.eraser_grasp_below_mm)}}


def _actions(st, stroke_list: StrokeList):
    ss = st.session_state
    with st.container(border=True):
        st.markdown("**Run**" + (f" · :orange[DRY RUN, {ss.dry_height_mm:g} mm above the board, no contact]"
                                 if ss.dry_run else ""))
        c1, c2 = st.columns([1, 1.3], vertical_alignment="bottom")
        c1.button("Simulate", on_click=widgets.start_job, width="stretch",
                  args=(ss, stroke_list, pen_settings(ss, ss.sim_backend), "Drawing (simulation)"),
                  help=f"Runs the drawing in the {services.BACKENDS[ss.sim_backend]} (set in Robot mode). "
                       "The simulated camera in Erase mode then sees it.")
        with c2:
            st.checkbox("Area clear, hand on the external stop", key="safe_draw")
            st.button("Draw on the robot", type="primary", on_click=widgets.start_job, width="stretch",
                      disabled=not ss.get("safe_draw"),
                      args=(ss, stroke_list, pen_settings(ss, "real"), "Drawing (robot)"))
        st.caption(f"Pen force {ss.pen_force:g} N, {ss.pen_speed:g} mm/s (Robot mode). "
                   f"The robot takes the pen from the pen stand and puts it back (Station mode).")
    widgets.run_panel(st)
