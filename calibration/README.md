# Calibration: board plane, pen tip, duster pad

Three steps, in this order. Each one writes a YAML file the next one (and `impedance_sim`) reads.
The code comes from Yash's branch (was `student_work_group_B/yash/`; his CAD, notes and viewers are still there). Every script explains itself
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

Step 1 in MuJoCo uses the sim's wrist D435 (where the URDF puts it) and calibrates once, with no
window. Put the arm where the camera sees all 4 markers:

```bash
FAKE_FRANKA_TOOL=pen FAKE_FRANKA_Q=-0.3769,-0.2338,-0.2943,-1.6116,-0.0687,1.3876,1.68 \
  python3 calibration_real.py --ip fake --marker-size 0.050
```

Or Yash's ROS sim:

```bash
ros2 launch sim/sim.launch.py                          # terminal 1, wait for "SIM READY"
python3 calibration_sim.py --joints -0.625 0.172 -0.238 -1.413 0.040 1.580 -1.645
python3 calibration_sim.py --selftest                  # no ROS: synthetic images vs. the truth
```

## After drawing: ink occupancy map (`occ_map.py`)

1. The arm moves to the **home pose**, where the camera sees the whole board. That's the
   `master_view_joints` that `calibration_real.py` saved, or `--home`. It's a slow joint move,
   checked against the board in the model, and the script asks before moving.
2. It takes 10 D435 frames, converts them to **grey**, and keeps the per-pixel median.
3. The 4 marker centres give a homography to the board, which yields a rectified grey board at
   2 px/mm.
4. Ink is any pixel darker than the local board by more than `--contrast` (40). This is
   Zhenghao's DarkInkDetector; markers and specks are dropped.
5. A grid covers the whole board, with cells of track − 2 × margin = 30 − 2 × 2.5 = **25 mm**.
   Each cell is `1` (ink), `0` (clean) or `-1` (unknown). Unknown means the tool in the gripper
   hides the cell or it's out of view. The tool is projected from the URDF camera mount, so its
   dark shape is never taken for ink, and a hidden cell is never reported as clean.

Output: the printed map plus `occ_map.yaml` (0/1/−1 grid, the ink cells' centres in board and
base frame), `occ_map.png` (overlay) and `occ_map_camera.png`. `build_map()` returns the same.

```bash
python3 occ_map.py --ip 172.16.0.2 --board board_calibration.yaml --tool pen          # real robot
FAKE_FRANKA_TOOL=pen FAKE_FRANKA_INK=IMPL python3 occ_map.py --ip fake --board ../impedance_sim/calib/sim_board.yaml --tool pen
python3 tests/test_occ_map.py                                                        # vs. the sim's true ink
```

The home pose matters: on Yash's mount the **pen tip is in the picture** (bottom of the image).
Looking straight down at the board, it hides ~9 cells, which come out as −1. The sim's home
pose (`master_view_joints` in `sim_board.yaml`: camera 0.66 m up, shifted 40 mm, image turned
180°) keeps the pen below the board in the picture, so there are 0 unknown cells. On the real
robot, pick the master view the same way: all 4 markers in view with the pen below the board.
The duster is out of the picture.

## Drawing (`draw.py`)

The strokes come from **Timo's drawing pipeline** (`../erasebot/erasebot/drawing`, imported from there, ported
from DrawBot). It parses the SVG, samples curves, simplifies to 0.2 mm, and orders the strokes by
nearest neighbour; `--fill` hatches filled areas. Placement: `--width` mm, centred, or top-left at `--x --y`
(mm from marker 3, y down, as in the SVG). The board is the 4 corners of `tcp_calibration.yaml` on the
plane the pen tip touched, used with the same nominal pen length.

Motion is the same as erasing: a joint move to 2 cm above the first stroke. Then **one** Cartesian
impedance motion for the whole drawing (`erase.wipe` with several strokes): down until `--force` (3 N),
follow the stroke with the force loop, pen up 10 mm, travel, down again. Then back to the start.

```bash
python3 draw.py --ip 172.16.0.2 --tcp tcp_calibration.yaml --svg ../erasebot/svg/impl.svg --width 200
FAKE_FRANKA_TOOL=pen python3 draw.py --ip fake --yes --tcp tcp_calibration.yaml   # sim: the pen leaves ink above 0.5 N
```

In MuJoCo, IMPL (6 strokes, 200 mm) came out clean at 3 N and 30 mm/s (force 90 % within 1.5–4.6 N). At
2 N and 50 mm/s the rigid sim pen hopped and the M's diagonals were dotted.

## Erasing the map (`erase.py`)

**Plan:** `trajectory.py` `grid_strokes()` builds the fewest, fastest strokes
over the 1 and −1 cells:
- It sweeps along rows or along columns, whichever is cheaper.
- Gaps are wiped through when that beats a lift.
- The row directions and whether to stay in contact between rows are chosen by dynamic
  programming.
- Stroke ends run 4.2 mm past the last cell centre, so the round pad covers the corners.

**Moving:** only the FR3's own controllers are used.
- In the air: joint position moves, to 3 cm above each stroke start and back.
- While wiping: one Cartesian impedance motion per stroke, driven by Cartesian velocity
  commands. It is soft into the board (`--stiffness` 1000 N/m, for the force loop) and stiff
  along it (`--lat-stiffness` 3000 N/m). The pad lags its reference by friction / stiffness: at
  0.3 × 10 N / 1000 N/m = 3 mm it cut the stroke corners and left ink there. The reference descends until the force reaches `--force`, follows the
  stroke, and sits `depth` below the touched plane. An outer loop trims `depth` from
  `O_F_ext_hat_K` until the force equals `--force`.
- It lifts and stops a stroke above 25 N, or if the pad is 15 mm below the plane.

```bash
python3 erase.py --ip 172.16.0.2 --duster duster_calibration.yaml --map occ_map.yaml --force 10 --rescan
# MuJoCo: start at the home pose with IMPL on the board; the pad wipes ink where it presses > 2 N
FAKE_FRANKA_INK=IMPL FAKE_FRANKA_Q=-0.3769,-0.2338,-0.2943,-1.6116,-0.0687,1.3876,1.68 \
  python3 erase.py --ip fake --yes --duster duster_calibration.yaml --map occ_map.yaml --rescan
```
`--rescan` goes back home, takes a new map and saves `occ_map_after.yaml`. Run
`erase.py --map occ_map_after.yaml` to wipe whatever is left.

**Whole pipeline in MuJoCo** (steps 1, 2, 3, `occ_map.py` and `erase.py`, each in its own process).
The true board was moved 25 mm, raised 12 mm, turned 6° and tilted 2.5°; only the fake knew this.
The drawings were random pictures' edges as pen lines (`FAKE_FRANKA_INK=img:<path>`). Both
boards ended with 0 ink pixels left (ground truth from the sim):

| | Result |
|---|---|
| 1 Board plane | markers within 2 mm of the truth (height 1–2 mm low), tilt 2.52° |
| 2 Pen | 5 contacts 0.00 mm RMS; length estimate 151.3 mm (true 150, nominal 155) |
| 3 Duster | 0.10 mm RMS; pad offset estimate 32.5 mm (true 31, nominal 36) |
| Map | 41 and 34 ink cells, 0 unknown, matching the drawing |
| Erase | 1 stroke each, force mean 10.0 N (90 % within 8.3–12.2 N), pad within 2.3 mm of the plan |

With 1000 N/m along the board, the pad was up to 6 mm off the plan at the turns and left two
specks. In the sim the pad also stick-slips (contact lost in ~27 % of the 5 ms samples).
Watch for chatter on the real board.

## Erase in one go, at least 10 N (`erase_board.py`)

One script, duster in the gripper: home (the board file's master view) → picture → occupancy map → erase plan →
wipe → back home, new picture, wipe what is left (up to `--passes`, 3) → report.

The wipe is the force method of `test_duster_force.py`, for whole strokes:
- force law on the Cartesian velocity, `v_down = gain × (target − F)`; target = `--min-force` (10 N) +
  `--force-margin` (2 N), because the lab slide at a 10 N target swung 9.4–12.9 N;
- the pad follows the stroke with feedback on where it **really** is (friction holds it back);
- the pad never stops on the board: corners rounded (12 mm), constant speed (20 mm/s), speed-up and slow-down
  only at the stroke ends. A pad that stops sticks, then jumps free, and the force collapses;
- stiffer into the board than the lab test (2000 N/m, gain 0.001: time constant 0.5 s instead of 2 s), so a
  dip when the joints reverse at a turn is caught faster;
- pad position from the joint angles with our model, not `O_T_EE`.

Stops (and lifts) above target + 8 N, if the pad is 15 mm below the duster plane, or if there is no contact
10 mm past it. Robot reflex 25 N (stop at 30 N). Prints per stroke: force mean / min / max and the share of the
time below 10 N; saves the samples (`samples_pass<k>_stroke<j>.npz`), maps and plans in `--out` (`erase_run/`).

```bash
python3 erase_board.py --ip 172.16.0.2 --board ../erasebot/config/board_calibration.local.yaml \
    --duster duster_calibration.yaml --plan-only          # first: home, picture, map, plan; nothing touched
python3 erase_board.py --ip 172.16.0.2 --board ../erasebot/config/board_calibration.local.yaml \
    --duster duster_calibration.yaml                      # then erase (asks before moving and before touching)
```

MuJoCo ("IMPL" on the sim board: 33 cells, one 859 mm stroke, clean after one pass, 46 s): force mean 11.9 N,
max 16.5 N, below 10 N 3 % of the time, in two ~0.4 s dips (down to ~4 N) where the joints reverse at the left
U-turns. Check the real robot's numbers on the first run.

## Tool station: pick and place (`pick_place.py`)

The pen and the duster stand beside the base (sim: +y side, the board is on -y): the pen tip-down
in a stand, the duster pad-down. Markers from Yash's sheet: **ID 4** (11 mm) on the pen's
**hexagonal cap face**, **ID 5** (16 mm) on the duster handle's end face. Those are the faces the
attachments' lip rests on, so the lip at the marker plane = the tool seated. There is no marker on
the stand.

1. The wrist camera looks from 0.40 m above the station, then from 0.20 m straight above the marker.
   An 11 mm marker's height is ~4 mm off from 0.40 m, ~1 mm from 0.20 m.
2. Pick: open, joint move to 10 cm above, straight down, grasp at the tool's width (pen 10.6 mm,
   duster 9.4 mm), straight up 12 cm. Only the marker's **position** is used; the hand comes
   straight down. The normal of an 11 mm marker was 5° off, enough to miss the stand's hole by 14 mm.
3. Place: back to where the marker was at the pick. A pen leaning in its stand (1 mm clearance) has
   its cap up to ~7 mm off the hole, so the pen's last 9 cm into the stand run under the FR3's
   Cartesian impedance, soft sideways (`--insert-stiffness` 300 N/m). The stand's 45° funnel
   then pushes the tip into the hole. The gripper opens only if the tool reached its seat
   (otherwise: lift, stop).

The other straight moves are joint position moves (IK every 2 mm), watching the force: stop above 5 N
going down onto a tool, 10 N putting it down, 20 N lifting it out.

```bash
python3 pick_place.py --ip 172.16.0.2 pick pen      # real robot: --station X Y = middle of the tool area
python3 pick_place.py --ip 172.16.0.2 place pen
FAKE_FRANKA_TOOL=station FAKE_FRANKA_VIEW=1 python3 pick_place.py --ip fake --yes demo   # MuJoCo
```

MuJoCo (`FAKE_FRANKA_TOOL=station`): the tools are free bodies. A grasp is a weld that switches on when
the gripper closes on a tool whose top is centred (±5 mm) at the lip (−2..+8 mm), as the V and the lip
do. Demo:
- **Pen:** found leaning 5.5 mm off the hole, picked, and put back. The funnel moved it 3.2 mm sideways.
  Its tip ended on the hole floor, 2.6 mm from the centre.
- **Duster:** picked and put back 1.1 mm from where it was.

Not done yet: `set_load` for the held tool. The real stand needs a funnel (or chamfer) at the top
of its hole.

## The whole job (`run_all.py`)

It runs the scripts one after the other, with the same arguments as by hand, in one process (so on MuJoCo
the tools and the ink carry over):

1. board (`calibration_real.py`)
2. pick pen (`pick_place.py pick pen`)
3. pen TCP (`tcp_calibration.py`)
4. draw (`draw.py`)
5. place pen
6. occupancy map (`occ_map.py`)
7. erase plan (`trajectory.py`)
8. pick duster
9. duster TCP (`tcp_calibration_duster.py`)
10. erase (`erase.py --rescan`)
11. place duster

It stops at the first failing step; `--from N` restarts there.

```bash
FAKE_FRANKA_TOOL=station FAKE_FRANKA_Q=-0.3769,-0.2338,-0.2943,-1.6116,-0.0687,1.3876,1.68 \
    python3 run_all.py --ip fake --yes --pen-length 0.155 --pad-offset 0.036     # nominal lengths 5 mm off
python3 run_all.py --ip 172.16.0.2 --from 2      # real robot: step 1 by hand (jog to the master view, click)
```

MuJoCo, board moved 25 mm / turned 6° / tilted 2.5° (only the fake knew), nominal lengths 5 mm off: all 11
steps passed in 215 s. Pen length estimate 151.2 mm (true 150). IMPL drawn at 2.9 N; the map found 29 cells
(letters + the pen calibration's 5 dots). One erase stroke at 10.1 N; 0 ink pixels left. Both tools went back.

## Live force display and video of the whole run

- `force_display.py`: a live window with the 6 axes (Fx Fy Fz Tx Ty Tz) of the **pen tip on the board**,
  from the FR3's `O_F_ext_hat_K`, with the torque moved to the tip and the sign flipped (pressing down
  gives Fz < 0). `draw.py` shows it by default (`--no-force-display`); `--force-log f.csv` saves it at 100 Hz.
  On the real robot, check the sign once by pressing the pen down.
- `tests/sim_demo.py --seed N --out DIR`: the whole `run_all.py` on MuJoCo with a random setup, recorded
  to `DIR/pipeline.webm`:
  - **Video layout:** the 3D scene, the live wrist camera, the 6-axis force of the held tool's tip, and
    the step name.
  - **Random:** the board's pose (up to 3 cm moved, 6° turned, 2.5° tilted), the SVG, and its size and place.
  - **Erasing:** one wipe pass removes the ink under the pressing pad with probability 0.75
    (`FAKE_FRANKA_ERASE_P`). `run_all.py` erases again on each rescan map while ink is left
    (`--erase-passes`, 4).
- Seed 1 (heart, board moved 30 mm and tilted 2.3°): every step passed. Ink after each erase pass:
  12,238 → 3,084 → 562 → 120 → 42 px, about ×0.25 per pass as set. 3 cells were left after 4 passes.
  Recording renders two 1280 × 720 images per frame, so the run took 15 min instead of 4 (on the Intel GPU).
  The videos (H.264 MP4, play on phones) and every file of that run: [`results/sim_seed1/`](results/sim_seed1/).

## Files

| Path | What |
|---|---|
| `calibration_sim.py` | Shared code: robot model (Pinocchio, from the URDF), marker detection, plane fit, YAML. Also the ROS-sim calibration |
| `urdf/` | `fr3_pen_camera.urdf.xacro` (FR3 + hand + D435 mount + tools), `build_urdf.py` |
| `meshes/` | Links to `../documents` (D435 mount) and `../impedance_sim/assets` (tools), no copies |
| `sim/` | Yash's ROS 2 sim (mock hardware + fake D435 rendering the markers) for `calibration_sim.py` |
| `occ_map.py` | Ink occupancy map from the wrist D435 after drawing |
| `pick_place.py` | Picks / puts back the pen and the duster by the markers on their top faces (pen: hexagonal cap) |
| `draw.py` | Draws an SVG with the pen: Timo's SVG -> strokes (`../erasebot/erasebot/drawing`, SVGs in `../erasebot/svg`), FR3 Cartesian impedance + force loop (3 N) |
| `trajectory.py` | Erase plan: `grid_strokes()` (used by `erase.py`); as a script it prints the plan and saves `erase_plan.png` |
| `force_display.py` | Live 6-axis force of the tool tip on the board (window + CSV); used by `draw.py` |
| `tests/sim_demo.py` | Random setup + `run_all.py` on MuJoCo, recorded as a video (`impedance_sim/sim_recorder.py`) |
| `run_all.py` | The whole job in order (board, pen, draw, map, duster, erase, tools back) |
| `erase_board.py` | One go: home, picture, map, plan, erase at ≥ 10 N (force law + pad position feedback), look again |
| `erase.py` | Wipes the map's ink cells: joint moves in the air, FR3 Cartesian impedance + force loop on the board |
| `tests/mujoco_fake/` | Fake pylibfranka on MuJoCo (joint position + Cartesian velocity modes) for every script here |
| `tests/test_occ_map.py` | `occ_map` vs. the true ink on the sim board |
| `tests/test_trajectory.py` | Every ink cell of random maps is wiped by the planned strokes |
| `print_marker_sheet.py`, `marker_sheet_A4.pdf` | Board markers |

## Known limits

- The FR3 force estimate is noisy (~0.5 N) and offset by any payload not set in Desk (pen or
  duster + camera ~0.1 kg). The scripts subtract the in-air value, but the live stop uses one
  sample of it, and `abs()` of the normal force can hide part of the push if the offset has the
  opposite sign. Check the printed "in-air force" on the first real run.
- The touch-off measures only along the normal: a tool tilted or off-centre in the holder shifts
  the drawing sideways, and nothing here sees it.
