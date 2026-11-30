"""EraseBot Studio: the web UI for drawing an SVG on a whiteboard and erasing it again with the Franka FR3.

Run from the erasebot folder:
    .venv/bin/streamlit run app/streamlit_app.py

The UI does no geometry or robot work itself: drawing comes from erasebot.drawing, the erase steps from
erasebot.pipeline, and every team part (camera, ink detection, planner, robot) from erasebot.services.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from erasebot import drawing, services                                   # noqa: E402
from erasebot.drawing.strokes import Placement, Stroke                    # noqa: E402
from erasebot.ui import board_page, drawing_page, erase_page, robot_page, state, station_page  # noqa: E402

st.set_page_config(page_title="EraseBot Studio", layout="wide")
st.markdown(
    """<style>
    .block-container { padding-top: 4rem; }   /* clears Streamlit's fixed header bar */
    .eb-title { font-size: 2rem; font-weight: 700; margin: 0 0 .2rem 0; letter-spacing: .01em; color: inherit; line-height: 1.2; }
    .eb-title .bot { color: #e0457b; }
    .status { display: inline-block; font-size: .85rem; color: #6a6f76; border: 1px solid #e3e5e8;
              border-radius: 999px; padding: 2px 10px; white-space: nowrap; margin-left: 4px; }
    section[data-testid="stSidebar"] { width: 380px !important; }
    .st-key-mode button { min-width: 6rem; padding: .45rem .8rem; }
    .st-key-mode button p { font-size: 1.05rem; font-weight: 600; }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(max_entries=8, show_spinner=False)
def parse(key: str, data: bytes):
    return drawing.load_svg(data)


@st.cache_data(max_entries=64, show_spinner=False)
def sample(_drawing, key: str, x: float, y: float, w: float, spacing: float, optimize: bool,
           fill: tuple | None) -> list[Stroke]:
    h = w * _drawing.aspect
    return drawing.svg_to_strokes(_drawing, Placement(x, y, w, h), spacing_mm=spacing, optimize=optimize,
                                  fill=drawing.FillSettings(*fill) if fill else None)


ss = st.session_state
state.init(ss)
board_page.load_saved_calibration(ss)    # config/board_calibration.yaml, if the board was calibrated before
board_page.apply_measured(ss)            # the board size measured with the camera holds in every mode

MODES = ["Drawing", "Erase", "Board", "Station", "Robot"]
if ss.get("mode") not in MODES:          # clicking the selected mode again deselects it: stay where we were
    ss.mode = ss.get("mode_last", "Drawing")
ss.mode_last = ss.mode
left, mid, right = st.columns([1.5, 3, 1.6], vertical_alignment="center")
left.markdown('<div class="eb-title">Erase<span class="bot">Bot</span> Studio</div>', unsafe_allow_html=True)
mid.segmented_control("Mode", MODES, key="mode", label_visibility="collapsed")
board = state.board(ss)
chips = [f"Simulate: {services.BACKENDS[ss.sim_backend]}",
         f"Board: {board.width_mm:.0f} × {board.height_mm:.0f} mm" + ("" if board.calibrated else " (not calibrated)")]
right.markdown('<div style="text-align:right">' + "".join(f'<span class="status">{c}</span>' for c in chips)
               + "</div>", unsafe_allow_html=True)
from erasebot.version import code_version  # noqa: E402
st.sidebar.caption(f"Code: {code_version()}")

if ss.mode == "Drawing":
    drawing_page.page(st, parse, sample)
elif ss.mode == "Erase":
    erase_page.page(st)
elif ss.mode == "Board":
    board_page.page(st)
elif ss.mode == "Station":
    station_page.page(st)
else:
    robot_page.page(st)
