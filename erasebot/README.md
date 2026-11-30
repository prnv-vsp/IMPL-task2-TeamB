# EraseBot Studio

The web app for drawing an SVG on the whiteboard with the Franka FR3 and erasing it again. It is ported from the
DrawBot app of assignment 1 (Streamlit, same board view), without RoboDK.

## Start

Once after cloning, create the double-click launcher (it needs this checkout's absolute path):

```bash
./install_launcher.sh        # -> EraseBot.desktop here + "EraseBot Studio" in the app menu
```

Then double-click `EraseBot.desktop` (if Ubuntu asks, right-click it and choose "Allow Launching"),
or run `./start_erasebot.sh`. The first start creates `.venv` and installs `requirements.txt`.
The server runs in the background (log: `logs/streamlit.log`) and the app opens at http://localhost:8501.
Stop it with `./stop_erasebot.sh`. Without hardware everything runs on fakes: a simulated camera that looks at a
simulated board, and a "UI demo" simulator that plays the paths back (Robot mode chooses it or MuJoCo for the
*Simulate* buttons). Ink drawn in Drawing mode with *Simulate* shows up in Erase mode, and *Simulate* there wipes it.

## Tests: 
Tests (from `erasebot/`): `../.venv/bin/python -m unittest discover -s tests` (or `python3 -m unittest discover -s tests` when `.venv` is activated).
Trajectory test grids are in `tests/supereasy_grid.py`, `tests/easy_grid.py`, `tests/medium_grid.py`, `tests/hard_grid.py`, and `tests/crazyhard_grid.py`. From this folder, run `python3 tests/test_trajectory.py easy` (or `supereasy` / `medium` / `hard` / `crazyhard`) to print one selected path, its length, bend count, turn cost, planning time, and visit-order grid, or run `python3 tests/test_trajectory.py benchmark` to compare distance-only and turn-aware routes.
The planner's default `turn_penalty=1.0` trades travel distance for fewer bends; use `turn_penalty=0` for distance-only planning, or adjust the value when calling `plan_erase_path`. This is a geometric proxy for smoother motion, not a robot-specific execution-time model.
Run all trajectory assertions (including randomized fuzz tests) with `python3 -m unittest discover -s tests -p "test_trajectory.py" -v`.

## Modes

| Mode | What |
|---|---|
| Drawing | Load or pick an SVG, place and scale it on the board, hatch fills, simulate it, draw it with the pen |
| Erase | Live camera, rectified board, the detected ink on the board plan (with a faint mm grid), grid cells, eraser path, erase, check, erase the rest |
| Board | Board size between the ArUco markers, load a calibration YAML, camera check (markers found, rectified image) |
| Station | Pen stand slots (pens), tool markers (pen cap, eraser), gripper settings |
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
| `erasebot/contracts.py`, `services.py`, `fakes.py`, `pipeline.py`, `board.py` | Interfaces, wiring, fakes, erase steps, board geometry |
| `svg/` | Sample drawings: `impl.svg` (for the video), a 100 mm circle, a filled circle for hatching, IMPL heart, robot face |
| `tests/` | Unit tests and a UI test of every mode with the fakes |
