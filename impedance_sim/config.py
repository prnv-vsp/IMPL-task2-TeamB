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

# Gripper: Franka width (= both fingers) when closed on the 27 mm duster handle
# in Yash's attachments (4.7 mm per finger, from the attachment's V geometry).
GRIP_WIDTH = 0.0094                      # m
GRIP_FORCE = 40.0                        # N, Franka Hand continuous force is up to 70 N
GRIP_EPSILON = 0.004                     # m, accepted width error (3D-print tolerance)

# RealSense D435 + Franka's printed mount on the hand (Yash's setup, +x screw hole).
# Desk's "Franka Hand" end effector does NOT include them -> added to set_load.
CAMERA_ON_HAND = True
CAMERA_MASS = 0.100                      # MEASURE: D435 (72 g) + mount + screws (kg)
CAMERA_COM_HAND = (0.049, 0.0, 0.047)    # m, in the hand frame (from Yash's placement)
STRIPE_OVERLAP = 0.25                    # fraction each stripe overlaps the previous one

# --- Wrist camera (sim): RealSense D435 colour stream on the Franka Hand ------
CAM_RES = (1280, 720)                    # width, height (px)
CAM_FOVY_DEG = 42.5                      # D435 colour, vertical (69.4 deg horizontal at 16:9)
# Camera optical centre in the HAND frame (z = tool axis, x = across the fingers'
# closing direction). It looks along the tool axis; image "up" is hand +x, so the
# narrow 42.5 deg side faces the duster and the duster stays out of the picture.
CAM_POS_IN_HAND = (0.050, -0.0325, 0.0525)  # colour lens in the hand frame: Yash's mount (URDF) +
                                            # Intel's D435 model, = erasebot/calibration.py T_hand_camera
CAM_LOOK_HEIGHT = 0.55                   # camera above the board centre for a photo (m)
ARUCO_SIZE = 0.05                        # black square of the board markers (m), DICT_4X4_50 ids 0-3
BOARD_TEX_PX_PER_MM = 2.0                # resolution of the board texture in the sim

# --- Ink in the sim (drawn on the board texture, wiped by the pad) -------------
INK_WIDTH = 0.004                        # whiteboard marker line width (m)
INK_RGB = (30, 30, 35)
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
CONTACT_FORCE = 10.0                     # desired push into the board (N)

# --- Cartesian impedance gains (full values; real robot starts scaled down) ---
K_TRANS = np.array([800.0, 800.0, 400.0])   # N/m, in BASE frame (z ~ board normal)
K_ROT = np.array([150.0, 150.0, 150.0])     # Nm/rad
K_NULLSPACE = 10.0                          # keeps elbow near the start posture
KI_TRANS = 1500.0                           # integral on position error, N/(m*s); 0 = off
I_FORCE_MAX = 15.0                          # N, cap on integral force
I_DECAY_TIME = 0.5                          # s, normal part of integral fades while pushing

# --- Limits mirrored from the real robot -------------------------------------
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)  # Nm
DTAU_MAX = 1.0                           # Nm per 1 ms tick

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
