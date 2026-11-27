# Calibration: board plane, pen tip, duster pad

Three steps, in this order. Each one writes a YAML file the next one (and `impedance_sim`) reads.
The code comes from Yash's branch (`student_work_group_B/yash/`). Every script explains itself
in its docstring (`python3 <script> --help`).

| # | Script | Does | Moves the robot? | Output |
|---|---|---|---|---|
| 1 | `calibration_real.py` | Board plane from the 4 ArUco markers (wrist D435) | **no**, read only | `board_calibration.yaml` |
| 2 | `tcp_calibration.py` | Pen tip touches the board at 5 points, force stop | yes (asks first) | `tcp_calibration.yaml` |
| 3 | `tcp_calibration_duster.py` | Same with the duster pad | yes (asks first) | `duster_calibration.yaml` |

Steps 2 and 3 correct step 1. The camera plane is only good to a few mm (hand -> camera comes
from the CAD mount, and solvePnP on 50 mm markers is a few mm off in depth). The touch-offs find
where the tool really meets the board. They take the tool length as a **nominal** value
(`--pen-length`, `--pad-offset`). A wrong length moves all 5 contacts by the same amount, so
drawing or wiping with that **same nominal value** on the touched plane is right. The length
estimate they print depends on the camera plane's height and is for information only.

## Setup (every terminal)

```bash
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash     # xacro + franka_description build the robot model
cd calibration
```

You also need pinocchio, OpenCV with `cv2.aruco`, numpy and PyYAML. The real robot needs
pylibfranka, and step 1 needs pyrealsense2. Ubuntu 22.04 + ROS 2 Humble + franka_ros2 v2.7.1,
as in Yash's README.

Markers: `marker_sheet_A4.pdf` (`print_marker_sheet.py`), IDs 0..3 = 50 mm board corners.
Print it at 100 % and measure the black square.

```
3 ---- 2
|      |      drawing x: 0 -> 1
0 ---- 1      drawing y: 0 -> 3
```

## On the real robot

Desk: Franka Hand as end effector, brakes open, FCI on, no other FCI client. Keep a hand on the
external stop for steps 2 and 3.

```bash
# 1. put the arm where the D435 sees all 4 markers (jog / hand guide), click in the window
python3 calibration_real.py --ip 172.16.0.2 --marker-size 0.050
# 2. pen in the gripper (hexagonal cap face against the attachments' lip)
python3 tcp_calibration.py --ip 172.16.0.2 --pen-length 0.150 --board board_calibration.yaml
# 3. duster in the gripper (handle end against the lip)
python3 tcp_calibration_duster.py --ip 172.16.0.2 --board board_calibration.yaml
# wipe on the touched plane (same nominal pad offset: impedance_sim/config.py DUSTER_PAD_BELOW_TCP)
cd ../impedance_sim && python3 run_real.py --ip 172.16.0.2 --mode wipe --calib ../calibration/duster_calibration.yaml
```

How steps 2 and 3 drive the robot: joint position moves (FR3 internal joint impedance) to 80 mm
and then 30 mm above each point. The descent is a Cartesian velocity command along -normal at
2 mm/s (FR3 internal Cartesian impedance, 1000 N/m). The force is the FR3's estimate
`O_F_ext_hat_K` (from its joint torque sensors) along the normal, minus its in-air value.
Contact is at 1 N and the arm stops at 3 N. libfranka's collision reflex is a second stopper:
it stops above `--reflex-force` + 5 N. No gains need tuning.

## Testing on MuJoCo (no robot)

`tests/mujoco_fake/pylibfranka.py` is a fake pylibfranka on Pranav's MuJoCo sim
(`../impedance_sim`): the same pylibfranka calls, with the FR3's joint-position and
Cartesian-velocity modes emulated in torque. The force is MuJoCo's exact contact force, with no
noise or offset. The board is `../impedance_sim/calib/sim_board.yaml`. True tool lengths in the
sim: pen tip 150 mm, duster pad 31 mm below the hand TCP.

```bash
export PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH
export FAKE_FRANKA_VIEW=1                      # MuJoCo viewer (real time); leave out for speed
FAKE_FRANKA_TOOL=pen python3 tcp_calibration.py --ip fake --pen-length 0.155 --board ../impedance_sim/calib/sim_board.yaml
python3 tcp_calibration_duster.py --ip fake --pad-offset 0.036 --board ../impedance_sim/calib/sim_board.yaml
```

Answer `y` at the prompt. Results (nominal deliberately 5 mm off):

| | Touched plane vs. true board | Contacts off the plane | Length estimate |
|---|---|---|---|
| Pen | 0.001 deg | 0.00 mm RMS | 150.0 mm (true 150) |
| Duster | 0.07-0.09 deg | 0.06-0.10 mm RMS | 31.2 mm (true 31) |

With a camera plane 3 mm too high, the touched planes come out the same, but the length
estimates are 3 mm off (147.0 / 28.2 mm). That is expected: see above. The flat pad scatters up
to ~0.5 mm (its rim touches first when the hand tilts ~1 deg under impedance); the pen ~0.1 mm.

Step 1 is not in MuJoCo yet (no camera there). Use Yash's ROS sim instead:

```bash
ros2 launch sim/sim.launch.py                          # terminal 1, wait for "SIM READY"
python3 calibration_sim.py --joints -0.625 0.172 -0.238 -1.413 0.040 1.580 -1.645
python3 calibration_sim.py --selftest                  # no ROS: synthetic images vs. the truth
```

## Files

| Path | What |
|---|---|
| `calibration_sim.py` | Shared code: robot model (Pinocchio, from the URDF), marker detection, plane fit, YAML. Also the ROS-sim calibration |
| `urdf/` | `fr3_pen_camera.urdf.xacro` (FR3 + hand + D435 mount + tools), `build_urdf.py` |
| `meshes/` | Links to `../documents` (D435 mount) and `../impedance_sim/assets` (tools), no copies |
| `sim/` | Yash's ROS 2 sim (mock hardware + fake D435 rendering the markers) for `calibration_sim.py` |
| `tests/mujoco_fake/` | Fake pylibfranka on MuJoCo for steps 2 and 3 |
| `print_marker_sheet.py`, `marker_sheet_A4.pdf` | Board markers |

## Known limits

- The FR3 force estimate is noisy (~0.5 N) and offset by any payload not set in Desk (pen or
  duster + camera ~0.1 kg). The scripts subtract the in-air value, but the live stop uses one
  sample of it, and `abs()` of the normal force can hide part of the push if the offset has the
  opposite sign. Check the printed "in-air force" on the first real run.
- The touch-off measures only along the normal: a tool tilted or off-centre in the holder shifts
  the drawing sideways, and nothing here sees it.
