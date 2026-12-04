# EraseBot Studio

The web app for drawing an SVG on the whiteboard with the Franka FR3 and erasing it again. It is ported from the
DrawBot app of assignment 1 (Streamlit, same board view), without RoboDK.

## Start

On a fresh PC (e.g. the robot's interface PC), run the setup once. It installs the missing system packages
(`python3-venv`, `python3-pip`, `git`; asks for sudo only then), creates `.venv`, installs everything, checks camera,
simulation, robot library and real-time, and creates the launcher:

```bash
./setup_pc.sh                # again any time; ./setup_pc.sh --fresh rebuilds the .venv
sudo ./setup_realtime.sh     # robot PC only, once: real-time permissions (then log out and in)
```

Or by hand: once after cloning, create the double-click launcher (it needs this checkout's absolute path):

```bash
./install_launcher.sh        # -> EraseBot.desktop here + "EraseBot Studio" in the app menu
```

Then double-click `EraseBot.desktop` (if Ubuntu asks, right-click it and choose "Allow Launching"),
or run `./start_erasebot.sh`. The first start creates `.venv`, installs `requirements.txt` (the UI) and then, one by
one, `requirements-robot.txt` (camera, simulation, robot): if one of those fails, the app starts without it.
The server runs in the background (log: `logs/streamlit.log`) and the app opens at http://localhost:8501.
Stop it with `./stop_erasebot.sh`. Without hardware everything runs on fakes: a simulated camera that looks at a
simulated board, and a "UI demo" simulator that plays the paths back (Robot mode chooses it or MuJoCo for the
*Simulate* buttons). Ink drawn in Drawing mode with *Simulate* shows up in Erase mode, and *Simulate* there wipes it.

Tests: `.venv/bin/python -m unittest discover -s tests`

## Modes

| Mode | What |
|---|---|
| Drawing | Load or pick an SVG, place and scale it on the board, hatch fills, simulate it, draw it with the pen (force control at the pen force) |
| Erase | Live camera, rectified board, the detected ink (white reflections ignored), grid cells (with padding), eraser path (the faster of row sweeps and Kai's order), erase with force control, check, erase the rest; "Repeat until clean" does home, check, re-plan and erase by itself |
| Board | Camera calibration of the board (4 ArUco markers + robot pose), board size, touch calibration of the pen and the eraser (runs Yash's touch-off scripts; the touched plane per tool), "Save as team standard" |
| Station | Gripper: open, grasp, measure the width per tool (pen and eraser are put in by hand); tool lengths. Not tested on the robot: pen stand slots, the eraser found by its marker, "Look closer" and "Pick eraser" |
| Robot | FR3 connection, home pose ("Go to home"), control mode (position, default, or impedance), press depth, force stop, smooth corners, pen force and speeds, simulator for *Simulate* (MuJoCo or UI demo), setup file, run log |

## On the robot

Every motion runs in its own real-time process (`erasebot/robot/worker.py`); the UI stays responsive and the
**Stop** button brakes smoothly. Drawing and erasing use the robot's own Cartesian pose controller (position control):
the path has rounded corners and a speed profile, so the commanded velocity never jumps
(`erasebot/robot/plans.py`), and a force controller presses the tool deeper or lifts it to keep the set force
(`erasebot/robot/pose_runner.py`). A force stop at 20 N slows the path down to a stop; the robot's own collision
reflex is set above it. The force along the board normal is plotted live with the target and the force stop.

Calibration files (in `config/`): `board_calibration.yaml` is the team standard (tracked); each PC works in
`board_calibration.local.yaml` (not tracked, so `git pull` never overwrites it). A new camera calibration keeps the
touched pen and eraser planes; the old file is backed up.

## Board coordinates

The UI uses mm with the origin at the top-left marker (3), x to the right, y down, the same as SVG.
The robot side (Pranav's control, Yash's calibration) uses the drawing frame: metres, origin at marker 0,
u towards marker 1, v towards marker 3. `erasebot/board.py` is the only conversion: `u = x/1000`, `v = (H - y)/1000`.

```
3 ---- 2
|      |
0 ---- 1
```

## How the team's parts plug in

Every part is a small interface in `erasebot/contracts.py` with a fake in `erasebot/fakes.py`; the real ones are
registered in `erasebot/services.py` and can be chosen in Erase mode (Developer: team parts). Who did what:
[../README_group.md](../README_group.md).

| Part | Contract | Input → output | Implementation |
|---|---|---|---|
| Ink detection (Wu) | `InkDetector.detect(frame)` | `CameraFrame` → `InkMask` (bool, same size as the camera image) | `vision/ink_grid.py` `DarkInkDetector` |
| Occupancy grid (Wu) | `GridCompressor.compress(board_mask, px_per_mm, eraser_width_mm)` | rectified board mask → `InkGrid` (cell diagonal < eraser width) | `vision/ink_grid.py` `BoxGridCompressor` |
| Eraser path (Kai, Wu) | `ErasePlanner.plan(grid, board, eraser_width_mm, selection)` | `InkGrid` → `StrokeList` (tool `"eraser"`, board mm) | `trajectory/erase_path.py` (Kai), `trajectory/choose.py` (the faster one) |
| Control (Pranav) | `Runner.start(job)`, `status()`, `stop()` | `Job` (strokes + board + settings) → runs in the background, reports `RunStatus` | `robot/runner.py` on `../impedance_sim/` |
| Calibration (Yash) | calibration YAML, touch-off scripts | `T_base_drawing` + `marker_centres_base`, read by `BoardGeometry.from_calibration` | `calibration.py`, `../calibration/` |

The rectification (camera image → board raster with the 4 ArUco markers) is in `erasebot/vision/rectify.py`.
The mask Wu returns is in image coordinates; the UI warps it onto the board before it is compressed into the grid.

## Folders

| Path | What |
|---|---|
| `app/` | Streamlit entry point and the board component (`app/board/index.html`) |
| `erasebot/drawing/` | SVG pipeline, hatching and pen colours (from DrawBot) |
| `erasebot/vision/` | ArUco detection, rectification, ink detection and grid, images for the board view |
| `erasebot/trajectory/` | Eraser path: Kai's planner and the choice of the faster path |
| `erasebot/robot/` | Real robot and simulation: runner, worker process, motion plans, position / force control, touch calibration, pick, home pose, gripper |
| `erasebot/ui/` | One module per mode, plus shared state and widgets |
| `erasebot/contracts.py`, `services.py`, `fakes.py`, `pipeline.py`, `board.py`, `station.py` | Interfaces, wiring, fakes, erase steps, board geometry, pen stand calibration |
| `svg/` | Sample drawings: `impl.svg` (for the video), a 100 mm circle, a filled circle for hatching, IMPL heart, robot face |
| `tests/` | Unit tests and a UI test of every mode with the fakes |
