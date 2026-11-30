# Impedance-controlled wiping: sim + real FR3

Cartesian impedance control that wipes a rectangle on a calibrated whiteboard
with the duster held in the Franka Hand (Yash's printed gripper attachments).
The sim has the real Franka Hand with moving fingers, Yash's attachments, duster
and D435 mount (`python view_model.py` to look at it). The pen with its holder is a second sim
tool (`--tool pen`, for drawing); the real-robot scripts use the duster. **One code path** for the simulator and
the real robot: same plans, controller, 1 kHz loop and safety checks; only the
robot backend differs.

```
board calibration YAML ──> board.py ──> trajectory.py ──┐
  (camera: Yash, or manual 4-point)                      ├─> control_loop.py ──> robot_interface
config.py ──> impedance.py ──────────────────────────────┘     (+ safety)       ├─ sim_robot.py   (MuJoCo)
                                                                                └─ franka_robot.py (pylibfranka)
```

## Files
| File | What |
|---|---|
| `config.py` | Every number. Lines marked **MEASURE** must be checked on the real setup |
| `sim_robot.py` | MuJoCo model: FR3 + Franka Hand (fingers move) + attachments + duster or pen + D435 mount + board |
| `assets/` | Yash's STLs (duster, pen with holder, gripper attachment, D435 mount), see `assets/README.md` |
| `view_model.py` | Look at the model (`--tool pen` for the pen): SPACE opens/closes the gripper, ENTER puts the pad / pen tip on the board |
| `gripper.py` | Franka Hand commands on the robot: `status / home / open / grasp` |
| `board.py` | Board frame from a calibration YAML (Yash's format); plane fit |
| `trajectory.py` | Board-frame plans: `hover`, `wipe`, `hold` probe; min-jerk timing |
| `impedance.py` | Cartesian impedance + nullspace + integral (bleeds off along the normal while pushing) |
| `control_loop.py` | The shared 1 kHz loop + per-tick safety checks + clean finish |
| `franka_robot.py` | Real FR3 backend (pylibfranka API checked against libfranka `main`) |
| `run_real.py` | **Run on the robot** (modes `float / hold / hover / wipe`) |
| `check_robot.py` | Pre-flight, **read only, never moves** |
| `calibrate_manual.py` | Backup calibration: touch 4 corners with the pad (no camera) |
| `run_sim.py` | Same modes in MuJoCo with a viewer (`--tool pen`: the pen tip follows the plan; `--ink`: the pad wipes scribbled ink) |
| `sim_camera.py`, `run_camera.py` | Sim wrist camera (D435 on the hand) and board ink (`BoardInk`); `photo()`: image + `K` + `T_base_camera`, ArUco check |
| `tests/` | Laptop tests + a **fake pylibfranka** (MuJoCo underneath) to run the real-robot scripts without a robot |

## Board calibration: two options, same file format
Both write `T_base_drawing` (origin corner 0, x → corner 1, z = board normal):
```
3 ---- 2
|      |
0 ---- 1
```
1. **Camera (Yash, ArUco + D435):** `../calibration/calibration_real.py` → `board_calibration.yaml`.
   Needs ROS 2 + franka_ros2 on the lab PC; **stop the ROS launch before running ours** (one FCI client at a time).
   Then `../calibration/tcp_calibration_duster.py` touches the board with the pad and writes the
   touched plane in this format (`duster_calibration.yaml`): wipe on that. See `../calibration/README.md`.
2. **Manual (backup):** guiding mode, pad flat on each corner, press Enter:
   ```bash
   python calibrate_manual.py --ip IP                                   # -> calib/board_manual.yaml
   python calibrate_manual.py --ip IP --compare board_calibration.yaml  # also compare with the camera
   ```
   A constant height difference between the two means `DUSTER_PAD_BELOW_TCP` is wrong.

The wipe area (`WIPE_U`, `WIPE_V`) is given in board coordinates (metres from corner 0)
and is the area that ends up clean: the path is inset by half the **effective contact width**
(`PAD_CONTACT_WIDTH`, tunable; the cloth touches with less than the 45 mm pad), and stripes
overlap by `STRIPE_OVERLAP`.

## On the lab PC

### Once
- `pip install pylibfranka` **matching the libfranka version the robot's system
  needs** (check the system version in Desk against Franka's compatibility table;
  Yash built against libfranka 0.20.4).
- `pip install numpy pyyaml matplotlib`. (`mujoco` is only needed for the sim/tests.)
- User in the `realtime` group (the loop asks for SCHED_FIFO; it prints whether it got it).

### Every session
Desk: **Franka Hand selected as end effector**, FCI on, brakes open. Duster handle in the
attachments' V, end against the lip, then `python gripper.py --ip IP grasp` (once after
power-on: `home` first). `run_real.py` refuses hover/wipe unless the gripper reports the duster
held at `GRIP_WIDTH` (9.4 mm). Someone holds the external stop. Then, in this order:

| # | Command | Moves? | Look for |
|---|---|---|---|
| 0 | `python tests/test_all.py` | no | ALL PASSED (on the lab PC too) |
| 1 | `python check_robot.py --ip IP --calib CALIB` | **no** | `layout conversion OK`, external force ~0 N, sensible pad height |
| 2 | `python check_robot.py --ip IP --guide-test` (move arm by hand) | by hand | Jacobian mismatch < 20 % |
| 3 | `python run_real.py --ip IP --mode float` | floats | `control_command_success_rate` ≥ 0.95, compute max < ~300 µs |
| 4 | `python run_real.py --ip IP --mode hold` | 5 cm up/down | resting offset; > 5 mm → add `--ki 1500` from now on |
| 5 | guide arm ~20 cm above the board, then `--mode hover --calib CALIB` | 5 cm above board | pad follows the zigzag without touching |
| 6 | `--mode wipe --calib CALIB --force 3` (+ `--ki 1500` if step 4 said so) | light contact | force ≈ 3 N, no safety stop. Stop *"asked to push … mm above the board"* = pad still hanging in the air → add `--ki 1500` |
| 7 | `--mode wipe --calib CALIB --force 10 --gain-scale 1.0 --ki 1500 --speed-scale 1.0` | full | force ≈ 10 N |

Every run saves `logs/real_<mode>_<time>.npz` + `.png`. `python plotting.py <file.npz>` re-plots.
`run_real.py` refuses to move if the pad is < 3 cm above the board, the entry point is
> 60 cm away, or the tool is > 45° from pointing down. `--mode wipe` requires an explicit `--force`.

### Safety (every 1 ms, sim and real)
Stops the motion cleanly (`motion_finished`) on: force along the normal > 25 N (20 ms filtered),
a push asked while the pad is > 10 mm above the board (it would fall and slam),
pad > 15 mm below the board surface, pad near the board but outside the wipe area,
speed > 0.5 m/s, tracking error > 10 cm, tilt > 15°, reach > 0.85 m, Ctrl-C, or any exception.
The robot's own collision reflex is set above that (40 N) as a backup.

## Bring-up defaults: why not "very low gains"?
Sim result (3 N push): lowering translational stiffness made the pad wipe **2–3 cm off
target** (joint friction holds a soft spring) **and** raised corner force spikes.
Defaults are therefore: translation × 0.5, rotation × 1.0 (keeps the pad flat), half
speed, integral off until `hold` shows the real friction offset. Sim friction is not
real friction, so step 4 decides.

| Sim, 3 N push, half speed | tracking (mean) | peak force |
|---|---|---|
| gain 0.3, no integral | 28 mm | 13.9 N |
| gain 1.0, no integral | 10 mm | 8.7 N |
| gain 1.0, integral 1500 | **1.5 mm** | 8.9 N |

## On a laptop
```bash
python run_sim.py --mode wipe                    # viewer
python run_sim.py --mode hover --headless --plot
python tests/test_all.py
# the real-robot scripts, against the fake pylibfranka (MuJoCo):
python run_real.py --fake-robot --mode wipe --calib calib/sim_board.yaml --force 10 --ki 1500 --yes
FAKE_FRANKA_VIEW=1 python run_real.py --fake-robot --mode hover --calib calib/sim_board.yaml --yes
python check_robot.py --fake-robot --calib calib/sim_board.yaml
python gripper.py --fake-robot grasp
python view_model.py                             # the model, gripper open/close
python view_model.py --tool pen                  # the same with the pen
python run_sim.py --tool pen --mode wipe --force 3   # pen tip along the zigzag, light contact
```
(`FAKE_FRANKA_TOOL=pen` puts the pen in the fake robot's hand, for `../calibration/tcp_calibration.py`.
Not for `run_real.py`: it always controls the duster pad, 31 mm below the TCP.)
Setup: Python with `mujoco numpy matplotlib pyyaml`, plus the FR3 model:
```bash
mkdir -p ~/franka_models && cd ~/franka_models
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set franka_fr3 franka_emika_panda   # arm + Franka Hand
```
`calib/sim_board.yaml` = Yash's simulated marker layout (board on the robot's right, surface z = −10 mm).

### Wrist camera (sim)
```bash
python run_camera.py              # drive to the photo pose, save logs/wrist_cam.png + .yaml
python run_camera.py --headless --height 0.45
python run_camera.py --wipe       # ink, photo, wipe, photo -> logs/wrist_cam_before/_after.png
python run_sim.py --ink           # any mode with ink on the board, wiped off in the viewer
```
Ink lives in the board texture (`robot.draw_ink(lines_uv)`, `scribble()`, `clear_ink()`,
`ink_fraction()`). The pad removes it under its `PAD_CONTACT_WIDTH` square wherever it presses
harder than `ERASE_MIN_FORCE`. `ink_fraction` is ground truth from the sim, not from the camera.
The sim board carries the real ArUco markers (DICT_4X4_50, ids 0–3, 50 mm) as a texture, so
EraseBot's `rectify` works on the photo unchanged. The camera looks along the tool axis from
`CAM_POS_IN_HAND` (**MEASURE** on the real mount); `look_pose()` puts it `CAM_LOOK_HEIGHT` above the
board centre, image long side along the board. `K` comes from the D435 colour FOV (no distortion);
`T_base_camera` is in the OpenCV convention. Needs `opencv-python` for the markers (without it the
board shows plain black squares). On a headless Linux box set `MUJOCO_GL=egl`.

## Not verified without the robot
- pylibfranka's array layouts: handled for every layout and **checked** (`check_robot.py`),
  but not seen on hardware.
- Python 1 kHz timing on the lab PC (WSL laptop: median 75 µs, rare OS spikes > 1 ms).
- `O_F_ext_hat_K` sign: safety uses the magnitude along the normal, so the sign doesn't matter.
- Tool numbers: **MEASURE** `DUSTER_PAD_BELOW_TCP` (31 mm from CAD, with the handle end
  against the lip; the cloth adds thickness), `DUSTER_MASS`, `PAD_CONTACT_WIDTH`, `CAMERA_MASS`.
- `set_load` = duster **+ D435 and mount** (Desk's "Franka Hand" doesn't include the camera).
  If the camera is off the hand, set `CAMERA_ON_HAND = False`. A wrong load shows up as a
  non-zero external force in `check_robot.py` with nothing touching.
- `GRIP_WIDTH` 9.4 mm is computed from the attachment and duster CAD; check what
  `gripper.py status` reports after a real grasp and update it.
- Sim simplification: the duster is fixed to the hand (a firm grasp, no slipping) and the
  board contact is a round patch of diameter `PAD_CONTACT_WIDTH`, not the mesh.
- Pen (sim only): the cap's hexagonal face rests against the attachments' lip, tip
  `PEN_TIP_BELOW_TCP` = 150 mm below the hand TCP from CAD (**MEASURE**), grip 10.6 mm, contact = a
  4 mm sphere at the tip. Fixed to the hand like the duster.
