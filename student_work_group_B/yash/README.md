# FR3 model, simulation and board calibration (Yash)

Robot model with the wrist camera and pen, a simulation where the arm moves and the camera
"sees" the board, and two scripts that find the whiteboard plane with 4 ArUco markers:
one that runs against the simulation and one for the real FR3 + Intel RealSense D435.

| Part | Files |
|---|---|
| Models | `urdf/fr3_pen_camera.urdf.xacro`, `meshes/` (Franka's D435 mount), `launch/view_model.*` |
| Simulation setup | `sim/sim.launch.py`, `sim/controllers.yaml`, `sim/fake_camera.py`, `sim/aruco_render.py`, `sim/sim.rviz` |
| Calibration in simulation | `calibration_sim.py` |
| Calibration on the real robot | `calibration_real.py` |
| Printable markers | `print_marker_sheet.py` -> `marker_sheet_A4.pdf` (board IDs 0-3, pen 4, duster 5) |
| Live D435 view (real camera, no ROS) | `camera_view.py` |
| Tool CAD (STEP) | `cad/`: pen, pen + attachment, duster, gripper attachment, caps, spring, D435 mount; `cad/step_to_stl.py` -> `meshes/tools/` |
| Pen-mount study notes | `handoff.md` (case A vs. B reachability, machine setup, gotchas) |
| Franka camera-mount guide | `docs/Franka_Camera_Mount_Guide_R02241.pdf` |

## Requirements

Ubuntu 22.04, ROS 2 Humble, and franka_ros2 built in `~/franka_ros2_ws`
(franka_ros2 v2.7.1, libfranka 0.20.4, franka_description 2.8.1). From apt:
`ros-humble-moveit`, `ros-humble-pinocchio`, `ros-humble-realsense2-camera`,
`ros-humble-realsense2-description`, `ros-humble-ros2-control`, `ros-humble-ros2-controllers`.
Python: numpy, OpenCV 4.7+ with `cv2.aruco`, matplotlib, PyYAML.

Every terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
cd student_work_group_B/yash
```

## Models

`urdf/fr3_pen_camera.urdf.xacro` = Franka's FR3 + Franka Hand, unchanged, plus:

- **D435 mount**: Franka's 3D-printable mount (`documents/FrankaPanda_RealSenseD435_Camera_Mount.STL`,
  linked from `meshes/`), screwed to the hand's M6 hole at x = +25 mm. The camera centre is 50 mm
  from the hand axis and its glass 65 mm below the flange, as in Franka's mounting guide (R02241, Fig. 1).
- **D435**: Intel's model (`realsense2_description`), looking along the fingers.
- **Pen in the hand** (optional): 150 mm cylinder, 16 mm diameter, starting at the TCP between the
  fingertips. `pen_case:=A` along the TCP z axis, `pen_case:=B` along the TCP x axis,
  `pen_case:=none` (default in the launch files) = empty hand.
- **Team CAD parts** (`tools:=true`, default): STEP files in `cad/`, converted to `meshes/tools/` by
  `cad/step_to_stl.py` (needs `pip install gmsh`; re-run it after changing a STEP file).
  - *Gripper attachment* on each finger. The Franka Hand's black pads are removed and the attachment
    slides over the bare metal finger (its slot takes the finger); its two slanted faces take the
    pad's place and form a V, so the two attachments hold the pen on 4 lines. Its back-wall hole lines
    up with the pad screw; the lip is at the hand end, so the pen can't be pushed up into the hand.
    The 28 mm cap sits in the V with the gripper closed to about 2 x 5.3 mm.
    `urdf/build_urdf.py` (xacro + this swap) is what the launch files and scripts call: Franka's
    hand macro has no option to drop the pads, so it replaces the finger visual with a pad-free copy.
  - *Pen with attachment* standing tip-down on the board at `pen_stand_x/y` (default 0.70, -0.20 m),
    near the front corner of the marker area. The 28 mm cap is where the gripper takes it; frame
    `pen_stand_tip` is the tip.
  - *Duster* pad-down beside it at `duster_x/y` (default 0.70, -0.30 m), 25 mm handle up.

  Both can be grasped from straight above at any hand yaw (checked with IK). In the sim they are
  fixed to the base: they show where things are, but don't move with the gripper yet.
- **Board**: 1.4 x 0.9 m plate on the robot's right (-y), drawing surface at z = -10 mm.
- `sim:=true` adds mock ros2_control hardware (simulation only).

Other arguments: `tools:=false`, `pen_stand_x/y`, `duster_x/y`, `camera_side:=-1` (mount on the other screw hole), `pen_length`, `pen_radius`,
`board_z`, `board_x_min/max`, `board_y_min/max`. View it with joint sliders:

```bash
ros2 launch launch/view_model.launch.py              # empty hand, pen + duster on the board
ros2 launch launch/view_model.launch.py pen_case:=B  # pen held in the hand instead
```

The xacro must be given by absolute path (the launch files and scripts do this), so the mesh path is absolute.

## Simulation

```bash
ros2 launch sim/sim.launch.py            # wait for "SIM READY"; RViz shows robot, markers, camera image
```

- The arm follows `/fr3_arm_controller/follow_joint_trajectory`, the same action name as on the
  real FR3, so scripts run unchanged. It uses a **position** controller on mock hardware, which
  is only for simulation (Franka's real controller sends torques).
- `sim/fake_camera.py` stands in for the D435: it takes the camera pose from TF, draws the 4 markers
  (50 mm, IDs 0-3 at (0.15,-0.55), (0.60,-0.55), (0.60,-0.25), (0.15,-0.25) m) and publishes
  `/camera/camera/color/image_raw` and `camera_info` like the RealSense driver.

## Markers

`marker_sheet_A4.pdf` (made by `python3 print_marker_sheet.py`): one A4 page, DICT_4X4_50, with
a mm/cm ruler on every marker and a 10 cm check bar.

| ID | Size | Where |
|---|---|---|
| 0-3 | 50 mm | board corners |
| 4 | 11 mm | top face of the pen cap |
| 5 | 16 mm | end face of the duster handle |

Print at 100 % / actual size, check the 10 cm bar and **measure the black square**. Board corners,
seen from above:

```
3 ---- 2
|      |      drawing x: 0 -> 1
0 ---- 1      drawing y: 0 -> 3
```

## Board calibration: one shot from a master view

Both scripts work the same way. You choose a **master view** once: a pose where the wrist camera
sees all 4 board markers fully. The script then

1. reads where the arm is, checks the straight joint-space move to the master view (joint limits,
   no part of the robot touches the board), shows it and asks, then moves there **slowly**
   (`--speed`, default 0.1 rad/s for the fastest joint);
2. averages the frames taken there (sim 15, real 30 with a stillness check). **All 4 markers must be
   in that one view**, otherwise it stops and says which are missing;
3. chains **base -> hand** (FK of the measured joints) **-> camera** (mount model) **-> marker**
   (ArUco + solvePnP, median over the frames) for each marker centre;
4. fits the plane from the **4 triple planes**: a plane through every 3 of the 4 centres
   (normal = cross product, pointing up), the 4 unit normals combined by least squares
   (n = normalised mean, the unit vector with the smallest sum of squared distances to all 4),
   and the offset d by least squares over all 4 points. Every triple plane is printed with its angle
   to the result and how far the 4th marker is from it, as a check;
5. prints the marker centres, the plane (`n . p + d = 0` and `z = a x + b y + c`), the drawing frame
   (origin marker 0, x towards marker 1, z = normal) and saves `board_calibration.yaml`
   (plus the triple planes and the master-view joints).

### In simulation: `calibration_sim.py`

```bash
ros2 launch sim/sim.launch.py                               # terminal 1, wait for "SIM READY"
python3 calibration_sim.py --save-pose master_pose.yaml     # store the arm's current pose
python3 calibration_sim.py --pose-file master_pose.yaml     # move there slowly, calibrate
python3 calibration_sim.py --joints -0.625 0.172 -0.238 -1.413 0.040 1.580 -1.645   # or give the angles
python3 calibration_sim.py --selftest                       # no ROS: synthetic images vs. the truth
```

The joints above put the camera 0.55 m straight above the sim's markers.

### On the real robot: `calibration_real.py`

No ROS at run time and **the robot is never moved**: pylibfranka only reads the joint angles,
pyrealsense2 reads the D435. Put the arm where the camera sees all 4 markers (Desk jogging or
hand guiding), e.g. J1..J7 = -45, 0, 0, -55, 0, 60, 90 deg.

```bash
# Desk: brakes open, FCI on; no franka_ros2 launch running; nothing else using the camera
source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash   # xacro for the model
source ~/IMPL_Assignemnt2_FR3/bin/activate                                       # pylibfranka 0.20.4, pyrealsense2
python3 calibration_real.py --ip 172.16.0.2 --marker-size 0.050
# without a robot connection: joint angles typed in [rad]
python3 calibration_real.py --joints -0.7854 0 0 -0.9599 0 1.0472 1.5708 --marker-size 0.050
```

A live window shows the camera with the markers outlined (green = usable, "4/4" counter).
Click in it (or press Space) to calibrate: 30 frames + joint angles, arm must stay still.
It prints and saves to `board_calibration.yaml` (section `board`, base frame, metres):

- **4 corner points** P0..P3: marker centres projected onto the fitted plane,
- **4 edges** P0->P1->P2->P3->P0: vector, length, unit direction,
- **normal**: unit vector pointing up out of the board,

plus the plane equation and `T_base_drawing`. Click again to redo, q / Esc to quit.

Extra checks after each calibration:

- **Depth**: distance to each marker from the D435 depth image vs. from the ArUco pose
  (catches a wrong `--marker-size`).
- **FK**: our model's `fr3_hand_tcp` vs. Franka's own `O_T_EE` (catches a wrong robot model;
  needs the Franka Hand set as end effector in Desk).

### Accuracy in simulation

With the 50 mm markers seen from 0.55 m, the markers' x/y come out within about 2 mm, but the
distance solvePnP gets from such a small marker is off by a few mm per marker, which tilts the
plane: about 0.9 deg on the flat sim board (up to 3.5 mm in height at the markers). The triple
planes agree with each other in that case, so the check doesn't catch it. Self-test with a tilted
board, by marker size: 50 mm 0.63 deg, 75 mm 0.43 deg, 100 mm 0.20 deg. Bigger board markers, or
using the D435 depth for each marker's distance, would improve this.

## Pen-tip (TCP) calibration: `tcp_calibration.py`

After the board calibration, with the pen in the gripper along the TCP z axis (pen case A).
The pen touches 5 points (board centre + 4 points 25 % in from the markers): it goes 30 mm
above each along the board normal, moves down slowly (2 mm/s) and watches the force along
the normal. Contact = first point above `--contact-force` (1 N), confirmed by the median
of the next 10 samples (a lone noise spike in the air is ignored, a bounce after the contact
doesn't move the point); it stops above `--stop-force` (3 N) or 15 mm past the camera plane. On the real robot the FR3's own
collision reflex (`--reflex-force`, 10 N) is a second stopper. All three are tunable.

Output (`tcp_calibration.yaml`): the plane through the 5 contacts (for the nominal pen tip,
so a pen-length error cancels out), the 4 board corners, edges and normal on that plane,
and a pen-length estimate (only as good as the camera plane's height).

```bash
# simulation: no contact physics, force = spring model with a hidden true pen (145 mm)
ros2 launch sim/sim.launch.py pen_case:=A pen_length:=0.145
python3 tcp_calibration.py --sim --yes --pen-length 0.150 --board board_calibration.yaml
# real robot (pylibfranka, lab PC with the real-time kernel; asks before moving)
python3 tcp_calibration.py --ip 172.16.0.2 --pen-length 0.150 --board board_calibration.yaml
```

ROS sim (spring model, at the old 5 mm/s): touched plane within 0.02 deg of the true board
(camera plane 0.79 deg), contacts within 0.11 mm of the fitted plane, all 0.5 mm deep
(= 1 N / the 2 N/mm sim spring).

### Tested on MuJoCo (real contact physics), through the pylibfranka code path

`tests/mujoco_fake/pylibfranka.py` adds the FR3's joint-position and Cartesian-velocity
modes (its internal controllers, emulated in torque) to Pranav's fake pylibfranka
(`impedance_sim`, branch `pranav-impedance-control-test`, checked out next to this repo).
The MuJoCo tool is the duster, so the touch-off is of the pad (truly 31 mm below the TCP,
given as 36 mm on purpose):

```bash
PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH python3 tcp_calibration.py --ip fake \
    --pen-length 0.036 --board board_calibration.yaml          # FAKE_FRANKA_VIEW=1 for the viewer
```

| | 5 mm/s (old default) | **2 mm/s (default)** |
|---|---|---|
| Peak force at the 5 points | 4.4 / 5.5 / 5.8 / 5.0 / **8.7 N** | 3.1 - 3.7 N |
| Touched plane vs the true (flat) board | 0.05 deg | 0.05 deg |
| Contacts off the fitted plane (RMS) | 0.03 mm | 0.06 mm |

**Why not 5 mm/s:** on a hard board the arm stops right at contact, but the impact alone
went up to 8.7 N, close to the 10 N reflex, with the stop set at 3 N. At 2 mm/s the impact
stays just above the 3 N stop, with the same accuracy. Slower is gentler (`--speed`).

MuJoCo also showed that the contact force **bounces** (spike on impact, single samples at
0 N, then settles around 2 N once the arm stops). The first version judged "contact" by the
last force sample and reported "no contact" after a real touch; now a descent counts as a
contact when it stopped on force, and the contact point needs the 10-sample confirmation.
Our URDF and MuJoCo's FR3 put the hand TCP at the same place (0.00 mm). Not covered: MuJoCo's
force is exact (the FR3's estimate is noisy, with an offset), and the real pen holder has
a spring, so its contact is softer than the MuJoCo pad's.

## Duster-pad calibration: `tcp_calibration_duster.py`

The same touch-off with the duster in the gripper (it imports `tcp_calibration.py`: same 5
points, moves, 2 mm/s descent, 1 N contact, 3 N stop). `--pad-offset` (hand TCP -> pad face,
default 31 mm from CAD = `impedance_sim/config.py` `DUSTER_PAD_BELOW_TCP`) replaces the pen
length; wipe with the same value. The output `duster_calibration.yaml` has both formats: ours
(`board`, `plane_normal_form`) and Pranav's (`T_base_drawing`), so
`impedance_sim/run_real.py --calib duster_calibration.yaml` wipes on the touched plane.

```bash
# MuJoCo (the fake's tool is the duster, truly 31 mm)
PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH python3 tcp_calibration_duster.py --ip fake \
    --board ~/Documents/IMPL-task2-TeamB-mujoco/impedance_sim/calib/sim_board.yaml
# real robot (asks before moving)
python3 tcp_calibration_duster.py --ip 172.16.0.2 --board board_calibration.yaml
```

MuJoCo, nominal 36 mm and a camera plane 3 mm too high: touched plane 0.09 deg from the true
board, contacts within 0.7 mm of the expected height, 0.10 mm RMS. The flat pad scatters more
than the pen tip (~0.5 mm): a ~1 deg hand tilt under impedance makes its rim touch first. The
offset estimate (28.2 mm) carries the camera's 3 mm error, as with the pen; wiping does not need it.

## Known limits

- **hand -> camera comes from CAD.** Expect a few mm of error until a hand-eye calibration
  (`cv2.calibrateHandEye`) replaces it. Verify by touching each marker centre with the pen tip
  and comparing with the `pen_tip` frame from FK.
- **Camera orientation.** The model has the D435's top facing away from the hand. If it is
  mounted the other way round, positions come out wrong: compare the live image with reality.
- **Lab PC software.** The course PC is set up with libfranka (and suggests pylibfranka).
  `calibration_real.py` needs pylibfranka (matching the robot's libfranka version), pyrealsense2,
  and xacro + franka_description for the model; check before the robot session.
