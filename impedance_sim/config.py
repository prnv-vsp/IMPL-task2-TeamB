"""All tunable numbers in one place. Units: metres, seconds, newtons, radians.

Values marked  MEASURE  are estimates that must be checked on the real setup.
"""
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- Paths -------------------------------------------------------------------
# FR3 model from MuJoCo Menagerie (downloaded outside the repo, see README).
FR3_MODEL_DIR = Path(os.environ.get(
    "FR3_MODEL_DIR",
    Path.home() / "franka_models" / "mujoco_menagerie" / "franka_fr3",
))
# Board used by the simulator (same file format as both calibration methods).
SIM_BOARD_YAML = HERE / "calib" / "sim_board.yaml"

# --- Control loop ------------------------------------------------------------
DT = 0.001                      # 1 kHz, same as the real FR3 (FCI)

# Franka "ready" pose. The sim starts here; the real robot starts wherever it is.
Q_START = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])

# Franka Hand with moving fingers, from MuJoCo Menagerie (same hand as on the FR3).
FRANKA_HAND_DIR = Path(os.environ.get(
    "FRANKA_HAND_DIR",
    Path.home() / "franka_models" / "mujoco_menagerie" / "franka_emika_panda",
))
ASSETS = HERE / "assets"                 # Yash's tool meshes (see assets/README.md)

# --- Tool: Franka Hand holding the team's duster (CAD from Yash's branch) ------
# The Franka Hand must be selected as end effector in Desk, so the robot's
# nominal EE (NE) frame is the hand TCP (between the fingertips).
HAND_TCP_FROM_FLANGE = 0.1034            # Franka Hand, fixed by Franka
HAND_MASS = 0.73                         # Franka Hand (sim only; Desk knows it on the robot)
# Duster in the gripper attachments' V, handle end pushed against their lip
# (pressing on the board pushes it there). From the meshes:
DUSTER_HANDLE_END_FROM_FLANGE = 0.0944   # lip's lower face, hand z
DUSTER_LENGTH = 0.040                    # handle end -> pad face (duster.stl)
DUSTER_PAD_BELOW_TCP = DUSTER_HANDLE_END_FROM_FLANGE + DUSTER_LENGTH - HAND_TCP_FROM_FLANGE
#                    = 0.031 from CAD.   MEASURE on the real tool (cloth adds thickness)
DUSTER_MASS = 0.03                       # MEASURE: weigh duster + cloth (kg)
PAD_RADIUS = 0.0225                      # round pad, 45 mm (flat face ~41 mm), geometry only
# The cloth does not touch with the whole face. Effective wiped width
# (diameter of the round contact patch in the sim):
PAD_CONTACT_WIDTH = 0.035                # MEASURE: width of the wiped trace (m)

# Gripper: Franka width (= both fingers) when closed on the eraser / duster handle in Yash's attachments.
# MEASURED on the FR3 (2026-11-30): the fingers stop at 13.7 mm on the real eraser. The attachment's V geometry
# gave 9.4 mm (4.7 mm per finger): with it every real grasp "failed" and the gripper let go of the force.
GRIP_WIDTH = 0.0137                      # m
GRIP_FORCE = 40.0                        # N, Franka Hand continuous force is up to 70 N
GRIP_EPSILON = 0.004                     # m, accepted width error (3D-print tolerance)

# --- Pen with its printed cap (Yash's pen_with_attachment.stl), SIM ONLY for now:
# the real-robot scripts still assume the duster. STL frame: axis z, tip at -107 mm,
# 28 mm cap from 0 to 52 mm, its hexagonal end (z 47..52 mm) towards the hand.
# Datum: the hexagonal face rests against the attachments' lip (the extrusion that
# stops the pen going further into the hand; it reaches 8.2 mm from the pen axis, the
# cap is 12..14 mm), the same stop as the duster handle.
PEN_CAP_END_FROM_FLANGE = DUSTER_HANDLE_END_FROM_FLANGE   # 0.0944, lip's lower face, hand z
PEN_CAP_TOP_IN_STL = 0.052               # m, hexagonal face in the STL frame
PEN_LENGTH = 0.159                       # hexagonal face -> tip (pen_with_attachment.stl)
PEN_TIP_BELOW_TCP = PEN_CAP_END_FROM_FLANGE + PEN_LENGTH - HAND_TCP_FROM_FLANGE
#                 = 0.150 from CAD.   MEASURE on the real tool
PEN_MASS = 0.02                          # MEASURE (kg)
PEN_TIP_RADIUS = 0.004                   # rounded tip in the STL; the sim's contact sphere
PEN_GRIP_WIDTH = 0.0106                  # m, 28 mm cap in the V: 5.3 mm per finger (Yash's URDF)
PEN_CAP_LENGTH = 0.062                   # m, the 28 mm cap below the hexagonal face; then the 17 mm barrel
PEN_BARREL_RADIUS = 0.0085

# --- Tool station beside the base (sim: tool="station"). The pen stands tip-down in a stand
# (a block with a square hole), the duster stands pad-down on the table. Each carries an ArUco
# marker on its top face (Yash's marker sheet, DICT_4X4_50), which is also the face the
# attachments' lip rests on: grasp = lip at the marker plane, fingers closed on the cap/handle.
PEN_MARKER_ID, PEN_MARKER_SIZE = 4, 0.011          # pen cap top face (24 mm flat)
DUSTER_MARKER_ID, DUSTER_MARKER_SIZE = 5, 0.016    # duster handle end face (25 mm flat)
PEN_STAND_XY = (0.42, 0.28)              # m, base frame: on the robot's left, the board is on its right
DUSTER_XY = (0.42, 0.40)
STAND_HOLE = 0.0095                      # m, half width of the square hole (barrel r 8.5 mm + 1 mm)
STAND_FLOOR = 0.005                      # m, hole bottom above the table
STAND_HEIGHT = 0.085                     # m, block top above the table (17 mm below the cap)
STAND_FUNNEL = 0.012                     # m, 45 deg chamfer at the top of the hole
OPEN_WIDTH = 0.040                       # m, gripper open around a tool (Timo's gripper_link)

# RealSense D435 + Franka's printed mount on the hand (Yash's setup, +x screw hole).
# Desk's "Franka Hand" end effector does NOT include them -> added to set_load.
CAMERA_ON_HAND = True
CAMERA_MASS = 0.100                      # MEASURE: D435 (72 g) + mount + screws (kg)
CAMERA_COM_HAND = (0.049, 0.0, 0.047)    # m, in the hand frame (from Yash's placement)
# Its colour camera in the sim (sim_camera.py), where Yash's URDF puts camera_color_optical_frame:
# hand (0.050, -0.0325, 0.0525), looking along hand +z, image right = hand +y, image down = hand -x.
# Exactly there, so the sim has no CAD error of its own (the D435 box is hidden from it).
CAM_POS_IN_HAND = (0.050, -0.0325, 0.0525)
CAM_RES = (1280, 720)                    # D435 colour stream, width x height
CAM_FOVY_DEG = 42.5                      # D435 colour, vertical (69.4 deg horizontal)
ARUCO_SIZE = 0.050                       # board markers (DICT_4X4_50, ids 0..3 at corners 0..3)
BOARD_TEX_PX_PER_MM = 2.0                # sim board texture resolution
INK_WIDTH = 0.004                        # sim whiteboard marker line width (m)
INK_RGB = (30, 30, 35)
STRIPE_OVERLAP = 0.25                    # fraction each stripe overlaps the previous one

# --- Wrist camera (sim), Zhenghao's additions (the camera itself: CAM_* above) ---
CAM_LOOK_HEIGHT = 0.55                   # camera above the board centre for a photo (m), sim_camera.look_pose

# --- Ink wiped by the held pad in the sim (MuJoCoRobot ink layer) -------------
ERASE_MIN_FORCE = 2.0                    # N, pad must press at least this hard to wipe ink off
ERASE_EVERY = 5                          # ticks between erase updates (5 ms; pad moves <= 0.5 mm)

# --- Area to wipe, in the BOARD (drawing) frame -------------------------------
# Drawing frame (both calibrations): origin = corner 0, x -> corner 1,
# z = board normal (up, out of the board), y = z cross x (towards corner 3).
#     3 ---- 2
#     |      |
#     0 ---- 1
WIPE_U = (0.075, 0.375)                  # along drawing x
WIPE_V = (0.05, 0.25)                    # along drawing y
STRIPE_SPACING = PAD_CONTACT_WIDTH * (1 - STRIPE_OVERLAP)   # derived, don't edit

# --- Motion ------------------------------------------------------------------
ENTRY_HEIGHT = 0.10                      # height above board when arriving / leaving
HOVER_HEIGHT = 0.05                      # 'hover' mode traces the zigzag at this height
APPROACH_HEIGHT = 0.03                   # last bit before touching is done slowly...
APPROACH_SPEED = 0.01                    # ...at this speed (m/s)
PRESS_TIME = 1.0                         # ramp push force up/down while standing still
TRAVEL_SPEED = 0.15                      # free-space moves (m/s)
WIPE_SPEED = 0.10                        # while in contact (m/s)
CONTACT_FORCE = 1.0                     # desired push into the board (N)

# --- Cartesian impedance gains (full values; real robot starts scaled down) ---
K_TRANS = np.array([800.0, 800.0, 400.0])   # N/m, in BASE frame (z ~ board normal)
K_ROT = np.array([150.0, 150.0, 150.0])     # Nm/rad
K_NULLSPACE = 10.0                          # keeps elbow near the start posture
KI_TRANS = 1500.0                           # integral on position error, N/(m*s); 0 = off
I_FORCE_MAX = 15.0                          # N, cap on integral force
I_DECAY_TIME = 0.5                          # s, normal part of integral fades while pushing

# --- Limits mirrored from the real robot -------------------------------------
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)  # Nm
DTAU_MAX = 0.5	                           # Nm per 1 ms tick

# --- Software safety (checked every tick, sim and real) ----------------------
SAFETY = dict(
    max_force=25.0,          # N, filtered force along board normal
    max_speed=0.5,           # m/s, pad speed
    max_track_error=0.10,    # m, pad <-> target distance
    max_tilt_deg=15.0,       # tool axis vs. target orientation
    min_height=-0.015,       # m, pad below board surface -> calibration wrong
    max_push_height=0.010,   # m, pushing while the pad is higher than this = it will fall and slam
    near_board=0.05,         # m, below this height the pad must be over the board...
    board_margin=0.05,       # ...i.e. inside the wipe area + this margin
    max_reach=0.85,          # m, from robot base
)

# --- Real robot ----------------------------------------------------------------
# Bring-up defaults. NOTE from sim: LOWER translational gains made tracking
# worse (joint friction holds a soft spring 2-3 cm off target) AND made
# corner force spikes bigger. So: moderate translation, full rotation (keeps
# the pad flat), half speed, integral off until 'hold' shows the real offset.
REAL = dict(
    gain_scale=0.5,          # translational stiffness scale (1.0 = K_TRANS)
    rot_gain_scale=1.0,      # rotational stiffness scale (1.0 = K_ROT)
    speed_scale=0.5,         # all trajectory speeds
    ki=0.0,                  # integral gain; sim value is KI_TRANS = 1500
    # set_collision_behavior: [lower, upper]. Upper = robot's own reflex.
    # Kept ABOVE our software force limit so our checks stop it first.
    collision_torque=([20.0] * 7, [40.0] * 7),
    collision_force=([20.0] * 6, [40.0] * 6),
)
