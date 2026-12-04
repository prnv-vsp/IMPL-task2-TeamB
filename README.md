# EraseBot: drawing and erasing a whiteboard with the Franka FR3 (Group B)

A web app (EraseBot Studio) lets a novice user draw an SVG drawing (e.g. "IMPL") on a whiteboard with a pen held by
the Franka Research 3 and erase it again with a duster. The camera on the robot's hand finds the board and the ink;
the robot calibrates the board by touching it, wipes only where there is ink, checks the result with a photo and
wipes again until the board is clean. Pen and eraser are put into the gripper by hand (the UI opens and closes it).

The assignment text is in [ASSIGNMENT.md](ASSIGNMENT.md); who did what is in [README_group.md](README_group.md).

## Team

| Member | Part |
|---|---|
| Yash | Calibration (board, pen, duster), CAD, hardware bring-up |
| Wu | Ink detection and occupancy map |
| Kai | Trajectory planning (eraser path) |
| Pranav | Impedance control, simulation |
| Timo | UI, integration, motion on the robot (position and force control) |

## Strategy

```
 camera (Intel D435 on the hand)                                  robot (FR3, pylibfranka, 1 kHz)
   |                                                                         ^
   v                                                                         |
 board calibration ---> pen / eraser touch calibration ---> motion plan ---> position control
 (4 ArUco markers,      (the tool touches 5 points:          (smooth, no      + force control
  robot pose)            the plane it really meets)           velocity jumps)  (pen / eraser: 10 N)
                                                                ^
 photo ---> ink mask ---> occupancy grid ---> eraser path ------+
            (dark vs.     (cells as wide as    (faster of: row sweeps
             board, no     the eraser, padded)  or Kai's shortest order)
             reflections)
```

1. **Calibrate the board once:** the wrist camera sees the 4 ArUco markers; with the robot pose at that moment
   (forward kinematics + hand-camera transform) the board's plane and frame are known in the robot base frame.
2. **Touch-calibrate each tool:** the pen and the duster each touch the board at 5 points at 2 mm/s with a force
   stop; the plane through the contacts is where that tool really meets the board (~0.1 mm). A tool-length error
   moves all its contacts alike, so each tool works on its own plane with its nominal length.
3. **Draw:** the SVG is turned into strokes (DrawBot pipeline of assignment 1: paths, hatching, stroke order), placed
   on the board and driven with the robot's own Cartesian pose controller. Corners are rounded with a speed profile
   so the commanded velocity never jumps; a force controller keeps the pen at its force.
4. **Erase:** from the home pose the camera takes a photo; the ink is found (white reflections are ignored),
   compressed into a grid of eraser-sized cells (with a small padding), and an eraser path is planned: the faster of
   row sweeps and Kai's shortest visiting order, judged by the duration of the real motion plan. With the eraser in the
   gripper the robot wipes with a controlled force (10 N), goes home, checks with a new photo and repeats on what
   is left until the board is clean.

Safety on the robot: a force stop (20 N, smooth slow-down), the robot's own collision reflexes above it, a
check of the start pose, a stop button that brakes smoothly, and every motion runs in its own real-time process.

## Implementation

| Folder | What | Mainly |
|---|---|---|
| [`erasebot/`](erasebot/README.md) | EraseBot Studio: the web UI (Streamlit) with the modes Drawing, Erase, Board, Station, Robot; drawing pipeline; ink detection and grid; eraser path planning; the robot runner (position / force control, touch calibrations, gripper, home pose, erase loop) | Timo; Wu (ink, grid), Kai (`erasebot/trajectory/`) |
| [`impedance_sim/`](impedance_sim/README.md) | Cartesian impedance controller, 1 kHz control loop with safety checks, MuJoCo simulation of the FR3 with gripper, tools, board and wrist camera; a fake robot interface for testing without hardware | Pranav |
| [`calibration/`](calibration/README.md) | Board calibration with the camera, pen and duster touch-off scripts (the UI runs them), robot model (URDF), ink occupancy map, a pick-and-place script, a stand-alone draw / erase pipeline | Yash |
| [`student_work_group_B/yash/`](student_work_group_B/yash/README.md) | CAD of the gripper attachments, pen holder, duster, camera mount; bring-up notes | Yash |
| `calibration_duster_yash/` | Snapshot of the duster calibration from the lab PC (2026-11-30) | Yash |
| [`HANDOFF_robot_bringup.md`](HANDOFF_robot_bringup.md) | Notes from the FR3 bring-up on the lab PC | Yash |
| `documents/` | Course material (FR3 manual, slides, CAD of the camera mount and wiping tool); `documents/project/`: our videos and pictures from the lab | – |

## How to start

On the lab PC (Ubuntu 22.04, real-time kernel, libfranka):

```bash
cd erasebot
./setup_pc.sh                # once: system packages, .venv, all Python packages, checks, desktop launcher
sudo ./setup_realtime.sh     # once on the robot PC: real-time permissions (then log out and in)
./start_erasebot.sh          # every time: starts the app and opens http://localhost:8501
```

Or double-click `erasebot/EraseBot.desktop`. Stop the app with `./stop_erasebot.sh`. Without a robot or camera the app
runs on fakes and the MuJoCo simulation (Robot mode → simulator), so every step can be tried on a laptop.
Desk: FCI on, brakes open, "Franka Hand" as end effector.

## Workflow at the robot

1. **Robot mode:** robot IP, "Check connection", set the home pose (camera sees the whole board).
2. **Board mode → "Calibrate with the camera":** the 4 markers in view, the robot standing still.
3. **Board mode → Touch calibration:** Tool *Pen*, pen in the gripper, "Touch on the robot", then "Use the touched
   plane for drawing". Tool *Eraser*, eraser in the gripper, the same, "Use the touched plane for erasing".
   "Save as team standard" makes this calibration the one every checkout starts with.
4. **Drawing mode:** choose `impl.svg`, place it, "Draw on the robot".
5. **Station mode:** change the tool by hand: "Open", take the pen out, put the eraser between the fingers, "Grasp"
   (the gripper knows each tool's width).
6. **Erase mode:** "1 · Look at the board" (photo, ink, cells, path), tick "Repeat until clean",
   "3 · Erase on the robot": the robot erases, goes home, checks and erases the rest by itself.

The force on the board is plotted live during every run (target and force stop drawn in).

## Not tested on the robot

Picking the tools by their ArUco markers is implemented but was not tried on the FR3 (the tools were changed by
hand): the eraser in the UI (Station mode: "Look closer", "Pick eraser"), pen and eraser in Yash's
`calibration/pick_place.py`.

## Videos and results

On the FR3 in the lab (2026-11-30):

| | |
|---|---|
| [Drawing](documents/project/drawing_robot_face.mp4) (59 s) | the robot draws `robot-face.svg` with the pen (position control with force control) |
| [Erasing](documents/project/erasing_robot_face.mp4) (64 s) | the robot erases it with the duster along the planned path |

The planned eraser path in Erase mode: the photo rectified onto the board, the cells with ink (pink, with the
padding) and the path of the eraser centre (red lines).

| Robot face: 68 cells, 1.72 m, ~26 s | Handwriting: 58 cells, 1.49 m, ~21 s |
|---|---|
| ![Planned eraser path over the robot face](documents/project/erase_path_robot_face.jpg) | ![Planned eraser path over handwriting](documents/project/erase_path_handwriting.jpg) |

## Tests

```bash
cd erasebot && .venv/bin/python -m unittest discover -s tests     # UI, planning, control, calibration (no robot)
cd impedance_sim && ../erasebot/.venv/bin/python tests/test_all.py  # controller and simulation
```
