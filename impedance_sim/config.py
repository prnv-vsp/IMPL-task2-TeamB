"""All tunable numbers in one place. Units: metres, seconds, newtons, radians."""
import os
from pathlib import Path

import numpy as np

# --- Paths -------------------------------------------------------------------
# FR3 model from MuJoCo Menagerie (downloaded outside the repo, see README).
FR3_MODEL_DIR = Path(os.environ.get(
    "FR3_MODEL_DIR",
    Path.home() / "franka_models" / "mujoco_menagerie" / "franka_fr3",
))

# --- Control loop ------------------------------------------------------------
DT = 0.001                      # 1 kHz, same as the real FR3 (FCI)

# Franka "ready" pose (same as libfranka examples), EE pointing down.
Q_START = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])

# --- Whiteboard (lies flat on the table, robot base at table height z=0) ----
BOARD_CENTER = np.array([0.50, 0.0])     # x, y of board centre in robot base frame
BOARD_SIZE = np.array([0.45, 0.60])      # x, y extent
BOARD_THICKNESS = 0.01
BOARD_TOP_Z = BOARD_THICKNESS            # board surface height

# --- Wiping tool (flange-mounted, measured from documents/wiping_tool.stl) ---
TOOL_LENGTH = 0.089                      # flange -> pad surface
PAD_HALF = 0.027                         # pad is ~54 x 54 mm
PAD_SOLREF = [0.02, 1.5]                 # contact softness (cloth is a bit compliant)

# --- Area to wipe (in base frame, on the board surface) ---------------------
WIPE_X = (0.40, 0.60)
WIPE_Y = (-0.15, 0.15)
STRIPE_SPACING = 0.04                    # < pad width so stripes overlap

# --- Motion ------------------------------------------------------------------
HOVER_HEIGHT = 0.05                      # above board before touching down
APPROACH_HEIGHT = 0.03                   # last bit is done slowly...
APPROACH_SPEED = 0.01                    # ...to avoid an impact spike (m/s)
PRESS_TIME = 1.0                         # ramp contact force up/down while standing still
TRAVEL_SPEED = 0.20                      # free-space moves (m/s)
WIPE_SPEED = 0.12                        # while in contact (m/s)
CONTACT_FORCE = 10.0                     # desired downward push (N)

# --- Cartesian impedance gains -----------------------------------------------
K_TRANS = np.array([800.0, 800.0, 400.0])   # N/m   (softer in z = board normal)
K_ROT = np.array([150.0, 150.0, 150.0])     # Nm/rad (stiff: keeps pad flat against friction)
K_NULLSPACE = 10.0                          # keeps elbow near Q_START
# Integral on position error: removes the offset joint friction causes with
# soft springs. Capped, and bled off along z while pushing on the board.
KI_TRANS = 1500.0                           # N/(m*s)
I_FORCE_MAX = 15.0                          # N, cap on integral force
I_DECAY_TIME = 0.5                          # s, bleed-off time constant

# --- Safety-ish limits (mirror the real robot) -------------------------------
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)  # Nm
DTAU_MAX = 1.0                           # Nm per 1 ms tick (libfranka examples use 1.0)
