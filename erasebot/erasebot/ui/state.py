"""Session state shared by all modes: defaults, values that survive mode switches, the log, the board."""
from __future__ import annotations

import time

import numpy as np

from ..board import BoardGeometry
from ..drawing.strokes import DEFAULT_PEN

DEFAULTS = {
    # board (Board mode)
    "board_w": 450.0, "board_h": 300.0, "margin": 40.0, "marker_mm": 50.0, "auto_size": True, "size_meas": None,
    "touch_speed_mm": 2.0, "touch_contact_n": 0.5, "touch_stop_n": 1.5, "touch_report": None, "touch_tool": "pen", "touch_job_tool": "pen",
    "eraser_cal_offset_mm": 40.0, "eraser_cal_below_mm": 30.0, "eraser_cal_stop_n": 10.0,
    "calib_T": None, "calib_T_eraser": None, "calib_source": None, "calib_warnings": [],
    # drawing (Drawing mode)
    "spacing": 2.0, "optimize": True, "pen": DEFAULT_PEN, "keep_colors": True, "view": "Artwork",
    "fill_on": False, "svg_key": None, "place": None, "aspect": 1.0, "last_nonce": None,
    # pen motion (Robot mode)
    "pen_force": 10.0, "pen_speed": 50.0, "travel_speed": 250.0, "lift_mm": 12.0,
    # erasing (Erase mode)
    "eraser_mm": 35.0, "erase_force": 10.0, "erase_home_after": True, "erase_speed": 80.0, "px_per_mm": 2.0,
    "erase_layers": ["Photo", "Ink", "Cells", "Path"], "max_rounds": 3, "erase_loop": False, "erase_pad": True, "erase_pad_mm": 5.0, "live_cam": True,
    "detector_name": "zhenghao", "compressor_name": "zhenghao", "planner_name": "auto (fastest)",
    # station (Station mode)
    "held_tool": "none", "grip_tool": "pen", "adapter_mm": 29.0, "grasp_force": 40.0, "grasp_speed": 0.05, "approach_mm": 80.0,
    "slot_1": DEFAULT_PEN, "slot_2": "empty", "slot_3": "empty", "slot_4": "empty",
    "pen_marker_id": 4, "pen_marker_mm": 11.0, "eraser_marker_id": 5, "eraser_marker_mm": 16.0,
    "stand_method": "teach", "stand_slots": {}, "stand_source": None, "eraser_pose": None, "eraser_marker_base": None,
    "eraser_seen_from_m": None, "safe_pick": False,
    "stand_marker_id": 6, "stand_marker_mm": 30.0, "stand_pitch_mm": 50.0, "stand_first_x_mm": 40.0,
    "stand_first_y_mm": 0.0, "stand_grasp_h_mm": 60.0, "pen_grasp_below_mm": 25.0, "eraser_grasp_below_mm": 9.0, "eraser_tip_mm": 40.4, "pen_tip_mm": 175.0,
    # robot (Robot mode)
    "dry_run": False, "dry_height_mm": 50.0, "real_gain_scale": 0.5, "real_rot_gain_scale": 0.5, "real_ki": 0.0, "real_speed_scale": 1.0, "real_settle_s": 1.5,
    "sim_use_real_controller": True, "sim_friction": 1.0,
    "control_mode": "position", "press_mm": 1.0, "position_max_force": 20.0, "position_corners": "smooth",
    "corner_cut_mm": 0.8,
    "rel_square_mm": 100.0, "rel_square_speed": 100.0, "sim_backend": "sim", "sim_speed": 4.0, "sim_fps": 10, "sim_display": "app", "cam_fps": 5, "robot_ip": "172.16.0.2", "camera_source": "auto",
    "log": [], "msg": None,
}

# Widget keys whose values must survive a mode switch (Streamlit drops a widget's value when it is not drawn).
KEEP = ("board_w", "board_h", "margin", "marker_mm", "auto_size", "touch_speed_mm", "touch_contact_n",
        "touch_stop_n", "touch_tool", "eraser_cal_offset_mm", "eraser_cal_below_mm", "eraser_cal_stop_n", "safe_touch", "spacing", "optimize", "pen", "keep_colors", "view",
        "fill_on", "fill_pen", "fill_spacing", "fill_min_seg", "fill_min_spacing", "fill_mode", "sample",
        "pen_force", "pen_speed", "travel_speed", "lift_mm", "eraser_mm", "erase_force", "erase_home_after", "erase_speed",
        "px_per_mm", "erase_layers", "max_rounds", "erase_loop", "erase_pad", "erase_pad_mm", "held_tool", "adapter_mm", "grasp_force", "grasp_speed",
        "approach_mm", "grip_tool", "dry_run", "dry_height_mm", "real_gain_scale", "real_rot_gain_scale", "real_ki", "real_speed_scale", "real_settle_s",
        "rel_square_mm", "rel_square_speed", "sim_use_real_controller", "sim_friction", "control_mode", "press_mm",
        "position_max_force", "position_corners", "corner_cut_mm", "safe_relative", "safe_home", "safe_pick", "eraser_tip_mm", "pen_tip_mm", "sim_backend", "sim_speed", "sim_fps", "sim_display", "cam_fps", "robot_ip", "camera_source", "safe_draw", "safe_erase",
        "slot_1", "slot_2", "slot_3", "slot_4", "pen_marker_id", "pen_marker_mm",
        "eraser_marker_id", "eraser_marker_mm", "stand_method", "stand_marker_id", "stand_marker_mm",
        "stand_pitch_mm", "stand_first_x_mm", "stand_first_y_mm", "stand_grasp_h_mm", "pen_grasp_below_mm",
        "eraser_grasp_below_mm", "teach_slot", "detector_name", "compressor_name", "planner_name", "live_cam")

# Saved in the setup file.
SETUP_FIELDS = ("board_w", "board_h", "margin", "marker_mm", "calib_T", "calib_T_eraser", "calib_source", "spacing", "optimize",
                "pen", "pen_force", "pen_speed", "travel_speed", "lift_mm", "eraser_mm", "erase_force",
                "erase_speed", "px_per_mm", "max_rounds", "erase_pad", "erase_pad_mm", "adapter_mm", "grasp_force", "grasp_speed", "approach_mm",
                "slot_1", "slot_2", "slot_3", "slot_4", "pen_marker_id", "pen_marker_mm",
                "eraser_marker_id", "eraser_marker_mm", "stand_method", "stand_slots", "stand_source",
                "stand_marker_id", "stand_marker_mm", "stand_pitch_mm", "stand_first_x_mm", "stand_first_y_mm",
                "stand_grasp_h_mm", "pen_grasp_below_mm", "eraser_grasp_below_mm", "real_gain_scale", "real_rot_gain_scale", "real_ki", "real_speed_scale",
                "real_settle_s", "eraser_tip_mm", "pen_tip_mm", "control_mode", "press_mm", "position_max_force", "position_corners", "corner_cut_mm", "sim_backend", "sim_speed", "cam_fps",
                "robot_ip",
                "camera_source")


def real_controller(ss) -> dict:
    """The real-robot controller settings every job carries in JobSettings.extra (Robot mode, "Real robot
    controller"). Defaults = tested on the FR3 (2026-11-23): stiffness x0.5, rotation x0.5, no integral, full speed,
    settle 1.5 s at the end."""
    return {"real_gain_scale": float(ss.real_gain_scale), "real_rot_gain_scale": float(ss.real_rot_gain_scale),
            "real_ki": float(ss.real_ki), "real_speed_scale": float(ss.real_speed_scale),
            "real_settle_s": float(ss.real_settle_s),
            "sim_use_real_controller": bool(ss.sim_use_real_controller), "sim_friction": float(ss.sim_friction),
            "control_mode": ss.control_mode, "press_mm": float(ss.press_mm),
            "position_max_force": float(ss.position_max_force), "position_corners": ss.position_corners,
            "corner_cut_mm": float(ss.corner_cut_mm), "eraser_tip_mm": float(ss.eraser_tip_mm),
            "pen_tip_mm": float(ss.pen_tip_mm)}


# Old defaults replaced by values tested on the FR3: a session that is still open, or a setup file saved before,
# still holds the old value; it is moved to the new one (a value someone changed on purpose is left alone).
RAISED_DEFAULTS = {"position_max_force": (15.0, 20.0),     # 2026-11-30: erasing stopped at 15 N
                   "pen_tip_mm": (90.0, 175.0),            # 2026-11-30: measured on the FR3
                   "touch_stop_n": (3.0, 1.5),             # 2026-11-30: the pen touch pressed too hard
                   "touch_contact_n": (1.0, 0.5),
                   "pen_force": (1.0, 10.0),               # 2026-11-30: the pen force is controlled now (position)
                   "eraser_tip_mm": (31.0, 40.4),
                   "erase_force": (1.0, 10.0)}             # 2026-11-30: 1 N (impedance default) wiped nothing          # 2026-11-30: Yash's touch-off measured 40.4 mm


def raise_old_defaults(ss) -> list[str]:
    changed = []
    for k, (old, new) in RAISED_DEFAULTS.items():
        if k in ss and ss[k] is not None and abs(float(ss[k]) - old) < 1e-9:
            ss[k] = new
            changed.append(f"{k} {old:g} -> {new:g}")
    return changed


def init(ss) -> None:
    for k, v in DEFAULTS.items():
        ss.setdefault(k, list(v) if isinstance(v, list) else v)
    if not ss.get("_old_defaults_checked"):                # once per session: a value set on purpose stays
        ss["_old_defaults_checked"] = True
        raise_old_defaults(ss)
    for k in [k for k in ss.keys() if k in KEEP]:
        ss[k] = ss[k]


def log(ss, msg: str) -> None:
    ss.log.insert(0, f"{time.strftime('%H:%M:%S')}  {msg}")
    del ss.log[300:]


def board(ss) -> BoardGeometry:
    T = None if ss.get("calib_T") is None else np.asarray(ss.calib_T, float)
    Te = None if T is None or ss.get("calib_T_eraser") is None else np.asarray(ss.calib_T_eraser, float)
    return BoardGeometry(width_mm=float(ss.board_w), height_mm=float(ss.board_h), margin_mm=float(ss.margin),
                         marker_size_mm=float(ss.marker_mm), T_base_drawing=T, T_base_drawing_eraser=Te,
                         source=ss.get("calib_source") or "size entered by hand",
                         warnings=list(ss.get("calib_warnings") or []))


def set_board(ss, geometry: BoardGeometry) -> None:
    ss.board_w, ss.board_h = geometry.width_mm, geometry.height_mm
    ss.marker_mm = geometry.marker_size_mm
    ss.calib_T = None if geometry.T_base_drawing is None else np.asarray(geometry.T_base_drawing).tolist()
    ss.calib_T_eraser = (None if geometry.T_base_drawing_eraser is None
                         else np.asarray(geometry.T_base_drawing_eraser).tolist())
    ss.calib_source = geometry.source
    ss.calib_warnings = list(geometry.warnings)


def message(st) -> None:
    """The result of the last button action, shown once at the top of the page."""
    msg = st.session_state.get("msg")
    if msg:
        kind, text = msg
        {"success": st.success, "warning": st.warning, "info": st.info}.get(kind, st.error)(text)
        st.session_state.msg = None
