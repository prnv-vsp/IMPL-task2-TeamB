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
| Tool CAD (STEP) | `cad/`: pen, pen + attachment, duster, gripper attachment, caps, spring, D435 mount |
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
- **Pen**: 150 mm cylinder, 16 mm diameter, starting at the TCP between the fingertips.
  `pen_case:=A` along the TCP z axis, `pen_case:=B` along the TCP x axis.
- **Board**: 1.4 x 0.9 m plate on the robot's right (-y), drawing surface at z = -10 mm.
- `sim:=true` adds mock ros2_control hardware (simulation only).

Other arguments: `camera_side:=-1` (mount on the other screw hole), `pen_length`, `pen_radius`,
`board_z`, `board_x_min/max`, `board_y_min/max`. View it with joint sliders:

```bash
ros2 launch launch/view_model.launch.py pen_case:=B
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
  (150 mm, IDs 0-3 at (0.15,-0.55), (0.60,-0.55), (0.60,-0.25), (0.15,-0.25) m) and publishes
  `/camera/camera/color/image_raw` and `camera_info` like the RealSense driver.

## Markers

```bash
python3 calibration_sim.py --print-markers markers/     # 4 A4 PDFs, DICT_4X4_50, IDs 0-3
```

Print at 100 % / actual size and **measure the black square** with a ruler. Stick them at the
board corners, seen from above:

```
3 ---- 2
|      |      drawing x: 0 -> 1
0 ---- 1      drawing y: 0 -> 3
```

## Calibration in simulation: `calibration_sim.py`

```bash
python3 calibration_sim.py --selftest      # no ROS needed: synthetic images, compares with the truth
python3 calibration_sim.py                 # with sim/sim.launch.py running; asks before each move
```

It moves the camera 0.50 m above the base plane, looking down at the front-right quadrant
(`--quadrant`, `--look-at X Y`), and steps over the quadrant's corners until all 4 markers were
seen. For each marker it chains **base -> hand** (FK of the measured joints) **-> camera** (mount
model) **-> marker** (ArUco + solvePnP, median of 15 frames), fits **z = a x + b y + c** by least
squares and prints the 4 marker centres, the plane equation and the drawing frame. Result:
`board_calibration.yaml`. Markers cut by the image edge are ignored.

In simulation it finds the markers to within about 1 mm and the plane to within 0.3 deg.

## Calibration on the real robot: `calibration_real.py`

The script **never moves the arm**. You drag the arm by hand (gravity compensation) until the
camera sees all 4 markers, then press Enter. If no pose sees all 4, capture several poses.

```bash
# 1  Franka, arm weightless (Desk: brakes open, FCI on). IP + namespace: franka_bringup/config/franka.config.yaml
ros2 launch franka_bringup example.launch.py controller_name:=gravity_compensation_example_controller
# 2  Camera
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true rgb_camera.color_profile:=1280,720,30
# 3  Live view: green = usable marker, orange = cut by the edge, "4/4" counter
ros2 run rqt_image_view rqt_image_view /calibration/overlay
# 4  Calibration: drag, let go, hold still, press Enter
python3 calibration_real.py --marker-size 0.150 --ns NS_1
```

Each capture averages 30 frames and is rejected if the arm moved more than 0.002 rad meanwhile.
Extra checks, printed when the topics exist:

- **Depth**: distance to each marker from the D435 depth image vs. from the ArUco pose
  (catches a wrong `--marker-size`).
- **FK**: our model's `fr3_hand_tcp` vs. Franka's own `current_pose` (catches a wrong robot model;
  needs the Franka Hand set as end effector in Desk).

Keep a hand on the external stop button: in gravity compensation the arm floats.

## Known limits

- **hand -> camera comes from CAD.** Expect a few mm of error until a hand-eye calibration
  (`cv2.calibrateHandEye`) replaces it. Verify by touching each marker centre with the pen tip
  and comparing with the `pen_tip` frame from FK.
- **Camera orientation.** The model has the D435's top facing away from the hand. If it is
  mounted the other way round, positions come out wrong: compare the live image with reality.
- **Lab PC software.** The course PC is set up with libfranka (and suggests pylibfranka).
  `calibration_real.py` needs ROS 2 Humble + franka_ros2 + realsense2_camera on that PC; check
  before the robot session.
- In simulation, oblique views from about 0.75 m give a height bias of up to about 6 mm,
  which comes from rendering and corner detection; straight-down views from 0.5 m are within 2 mm.
