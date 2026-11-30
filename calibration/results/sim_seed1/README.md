# Recorded MuJoCo run: the whole pipeline, seed 1

Made with `python3 tests/sim_demo.py --seed 1` (it runs `run_all.py` on the MuJoCo fake).

| Video | Length |
|---|---|
| `pipeline_4x.mp4` | 4:02, 4x speed |
| `pipeline_realtime.mp4` | 16:10, sim time |

H.264, 1440x540. Each frame: the 3D scene, the live wrist D435 feed, the 6-axis force of the held tool's
tip on the board, and the current step.

## Random setup
- Board moved (+27, -11, +6) mm and tilted 2.3 / -1.8 deg (`true_board.yaml`, known only to the fake).
- Drawing `impl-heart.svg`, 161 mm wide.
- Nominal pen length and pad offset 5 mm off (the TCP calibrations find the real ones).
- One erase pass wipes the ink under the pressing pad with probability 0.75.

## Result
All 11 steps passed (897 s). Ink on the board per erase pass, in pixels:
12238 -> 3084 -> 562 -> 120 -> 42, so 3 cells still had ink after the 4 passes.

## Files, in the order the steps write them
| File | Step |
|---|---|
| `board_calibration.yaml` | 1 board plane from the 4 ArUco markers |
| `tcp_calibration.yaml` | 3 pen tip touches -> touched plane |
| `occ_map.yaml/.png`, `occ_map_camera.png` | 6 occupancy map of the drawing |
| `erase_plan.yaml/.png` | 7 erase strokes |
| `duster_calibration.yaml` | 9 duster pad touches -> touched plane |
| `occ_map_after.*`, `occ_map_after2..4.*` | 10 rescan after each erase pass |
| `true_board.yaml` | the real (random) board pose, for checking |
