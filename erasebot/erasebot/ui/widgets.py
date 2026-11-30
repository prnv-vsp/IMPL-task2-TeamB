"""Shared UI pieces: the board component and the live run panel."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import streamlit.components.v1 as components

from .. import services
from ..board import BoardGeometry
from ..contracts import Job, JobSettings
from ..drawing.strokes import StrokeList
from . import state

_COMPONENT_DIR = Path(__file__).resolve().parents[2] / "app" / "board"
_board_component = components.declare_component("erasebot_board", path=str(_COMPONENT_DIR))


def board_view(board: BoardGeometry, *, key: str, view: str = "art", place=None, aspect=1.0, art=None,
               strokes=None, recolor=None, layers=None):
    """The board to scale. view: "art", "path" (drawing, draggable) or "erase" (read-only layers)."""
    return _board_component(
        board={"w": board.width_mm, "h": board.height_mm, "margin": board.margin_mm, "marker": board.marker_size_mm},
        place=place, aspect=aspect, art=art, view=view, strokes=strokes or [], recolor=recolor or {},
        layers=layers or {}, reach=_reach(board), key=key, default=None)


def _reach(board: BoardGeometry):
    """The disc the robot reaches on the board, [cx, cy, r] in mm; outside it is shaded. None: not calibrated."""
    from ..board import reach_circle
    c = reach_circle(board)
    return None if c is None else [round(v, 1) for v in c]


def start_job(ss, strokes: StrokeList, settings: JobSettings, name: str) -> None:
    """Button callback: hand a job to the runner of the chosen backend. Result goes to ss.msg."""
    board = state.board(ss)
    if not strokes.strokes and settings.extra.get("mode") not in ("touch", "relative_square", "home", "pick", "eraser_calib"):
        ss.msg = ("warning", "Nothing to run: no strokes.")
        return
    busy = services.busy()
    if busy:
        ss.msg = ("error", f"Not started: the {services.BACKENDS[busy]} is still running a job.")
        return
    try:
        runner = services.runner(settings.backend, board)
        runner.start(Job(strokes, board, settings, name))
        ss.run_backend = settings.backend
        ss.run_name = name
        ss.run_started_at = time.time()
        state.log(ss, f"Started {name} on {services.BACKENDS[settings.backend]} ({len(strokes.strokes)} strokes)")
        ss.msg = None
    except services.NotAvailable as exc:
        ss.msg = ("warning", str(exc))
    except Exception as exc:              # a runner refusing a job (e.g. board not calibrated) must never crash the page
        ss.msg = ("error", f"Could not start {name}: {exc}")


def stop_job(ss) -> None:
    backend = ss.get("run_backend")
    if backend:
        try:
            services.runner(backend, state.board(ss)).stop()
            state.log(ss, "Stopped by the user")
        except services.NotAvailable:
            pass


def _runner(ss):
    backend = ss.get("run_backend")
    if not backend:
        return None
    try:
        return services.runner(backend, state.board(ss))
    except services.NotAvailable:
        return None


def current_status(ss):
    backend = ss.get("run_backend")
    if not backend:
        return None
    try:
        return services.runner(backend, state.board(ss)).status()
    except services.NotAvailable:
        return None


def run_panel(st, *, on_finish=None) -> None:
    """Progress of the current job, refreshed every 0.5 s while it runs. on_finish(status) runs once at the end."""
    ss = st.session_state

    running = (current_status(ss) or _Idle).running
    fps = int(ss.get("sim_fps", 10)) if ss.get("run_backend") == "sim" else 4

    @st.fragment(run_every=1.0 / fps if running else None)
    def live():
        status = current_status(ss)
        if status is None:
            return
        name = ss.get("run_name", "job")
        with st.container(border=True):
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            c1.markdown(f"**{name}** · {services.BACKENDS.get(ss.run_backend, ss.run_backend)} · {status.state}")
            c2.button("Stop", on_click=stop_job, args=(ss,), disabled=not status.running, type="primary",
                      width="stretch", key="stop_" + name)
            preparing = status.running and status.progress <= 0.0
            text = status.message or f"stroke {status.stroke_index}"
            if preparing:
                waited = time.time() - ss.get("run_started_at", time.time())
                text = f"⏳ {text} · {waited:.0f} s (the robot does not move yet)"
            st.progress(min(max(status.progress, 0.0), 1.0), text=text)
            if status.state == "error":
                st.error(status.message)
            if status.log:
                with st.expander("Job log", expanded=status.state == "error"):
                    st.code("\n".join(status.log[-40:]), language=None)
            runner = _runner(ss)
            image = runner.sim_view() if hasattr(runner, "sim_view") else None
            if status.forces:
                force_chart(st, status, wide=image is None)
            if image is not None:
                st.image(image, width="stretch", caption="MuJoCo simulation (the pen is shown as the duster)")
        seen = ss.get("run_seen")
        if status.running:
            ss.run_seen = "running"
        elif seen == "running":
            ss.run_seen = status.state
            state.log(ss, f"{name}: {status.state} {status.message}".strip())
            if on_finish:
                on_finish(status)
            st.rerun()                     # whole page: board, metrics and buttons follow the new state
    live()


def force_chart(st, status, wide=True):
    """Live force along the board normal: the current value and the last seconds as a curve."""
    import pandas as pd
    t, f = zip(*status.forces)
    c1, c2 = st.columns([1, 4] if wide else [1, 3], vertical_alignment="center")
    c1.metric("Force on the board", f"{status.force_n or 0.0:.1f} N",
              help="Along the board normal, 20 ms average. The safety stop is at 25 N.")
    c2.line_chart(pd.DataFrame({"time (s)": t, "force (N)": f}), x="time (s)", y="force (N)", height=150)


class _Idle:
    running = False


def tool_layer(ss):
    """[x, y, down] of the tool for the board view while a job runs, else None."""
    status = current_status(ss)
    if status is None or not status.running or status.tool_xy_mm is None:
        return None
    return [round(status.tool_xy_mm[0], 1), round(status.tool_xy_mm[1], 1), bool(status.tool_down)]


def wait_until_idle(ss, timeout_s=0.0) -> None:
    end = time.time() + timeout_s
    while time.time() < end and (current_status(ss) or _Idle).running:
        time.sleep(0.05)
