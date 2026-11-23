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
| Drawing | Load or pick an SVG, place and scale it on the board, hatch fills, simulate it, draw it with the pen |
| Erase | Live camera, rectified board, the detected ink on the board plan (with a faint mm grid), grid cells, eraser path, erase, check, erase the rest |
| Board | Board size between the ArUco markers, load a calibration YAML, camera check (markers found, rectified image) |
| Station | Pen stand slots, calibrated by teaching, a stand marker or the pen-cap marker; eraser found by its marker; gripper settings |
| Robot | FR3 connection, simulator for *Simulate* (MuJoCo or UI demo), pen force and speeds, setup file, log |

## Board coordinates

The UI uses mm with the origin at the top-left marker (3), x to the right, y down, the same as SVG.
The robot side (Pranav's control, Yash's calibration) uses the drawing frame: metres, origin at marker 0,
u towards marker 1, v towards marker 3. `erasebot/board.py` is the only conversion: `u = x/1000`, `v = (H - y)/1000`.

```
3 ---- 2
|      |
0 ---- 1
```

## For teammates: where your part plugs in

Every part is a small interface in `erasebot/contracts.py` with a fake in `erasebot/fakes.py`.
To plug in the real one, add its factory in `erasebot/services.py`. It can then be selected in the UI.

| Who | Contract | Input → output |
|---|---|---|
| Wu | `InkDetector.detect(frame)` | `CameraFrame` → `InkMask` (bool, same size as the camera image) |
| Wu | `GridCompressor.compress(board_mask, px_per_mm, eraser_width_mm)` | rectified board mask → `InkGrid` (cell diagonal < eraser width) |
| Kai | `ErasePlanner.plan(grid, board, eraser_width_mm, selection)` | `InkGrid` → `StrokeList` (tool `"eraser"`, board mm) |
| Pranav | `Runner.start(job)`, `status()`, `stop()` | `Job` (strokes + board + settings) → runs in the background, reports `RunStatus` |
| Yash | calibration YAML | `T_base_drawing` + `marker_centres_base`, read by `BoardGeometry.from_calibration` |

The rectification (camera image → board raster with the 4 ArUco markers) is in `erasebot/vision/rectify.py`.
The mask Wu returns is in image coordinates; the UI warps it onto the board before it is compressed into the grid.

## Folders

| Path | What |
|---|---|
| `app/` | Streamlit entry point and the board component (`app/board/index.html`) |
| `erasebot/drawing/` | SVG pipeline, hatching and pen colours (from DrawBot) |
| `erasebot/vision/` | ArUco detection, rectification, images for the board view |
| `erasebot/ui/` | One module per mode, plus shared state and widgets |
| `erasebot/contracts.py`, `services.py`, `fakes.py`, `pipeline.py`, `board.py`, `station.py` | Interfaces, wiring, fakes, erase steps, board geometry, pen stand calibration |
| `svg/` | Sample drawings: `impl.svg` (for the video), a 100 mm circle, a filled circle for hatching, IMPL heart, robot face |
| `tests/` | Unit tests and a UI test of every mode with the fakes |
