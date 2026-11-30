# Handoff: FR3 pen reachability (IMPL Assignment 2)

**Status (2026-11-17):** working end to end in simulation. One run with stronger IK
sampling was still in progress when this was written, so the box sizes below are provisional.

## Goal

A Franka FR3 must write and erase on a board next to its base. The tool will hold a pen and
an eraser at 90° to each other. Before building it, we compare two ways of mounting a pen:

| Case | Pen mounted along | To draw straight down, the hand… |
|---|---|---|
| A | the hand's TCP z axis | points down (the usual pose) |
| B | the hand's TCP x axis (90° to z) | lies sideways (wrist rotated 90°) |

For each case we answer three questions:
1. Which part of the table (the robot's base plane) can the pen tip reach while pointing straight down?
2. What is the largest box it can draw there?
3. Can the robot actually draw that box? This is checked in simulation.

Current model: **15 cm pen** held between the closed fingers of the Franka Hand. The pen's
datum end is at the TCP (the point between the fingertips).

## Results so far

| | Reachable table area | Largest box (both on the robot's right side) | Pen lifts to draw it |
|---|---|---|---|
| A: pen vertical | ≈ 2.00 m² | 112 × 42 cm = 0.47 m² | 4 |
| B: pen rotated 90° | ≈ 2.64 m² | 126 × 50 cm = 0.63 m² | 0 (one stroke) |

- **Rotating the end effector does not cost workspace. It gains about 30% of reachable area
  and about 34% of box area on the same side of the robot.** B also draws the whole box in
  one stroke. A's far corners are at full arm stretch: the pen can touch the table there but
  not lift away, so the arm needs pen lifts.
- **Box sizes are sensitive to IK sampling.** With 10 random IK starts per point, some
  reachable points fail by bad luck. That puts false holes in the map and makes the 1 cm
  re-check shrink boxes for no real reason. `robot.PenRobot.solve` now uses 40 starts. A
  fresh run with that setting (`run_all.sh --force`) was in progress, so re-run it and take
  its numbers as final.
- **The side matters.** Each case's best box can land on a different side of the robot,
  because the four sides come out close. For a fair comparison, both boxes are put on the
  same side: by default, the side where A's box fits best. Use `max_box.py --side` to choose.

## Machine setup (done once)

Ubuntu 22.04, ROS 2 Humble Desktop and MoveIt (`ros-humble-moveit`) from apt.

```bash
# 1. venv that can see ROS's Python packages
cd ~ && python3 -m venv IMPL_Assignemnt2_FR3 --system-site-packages

# 2. franka_ros2 (humble branch, checked out at 3b50164 = v2.7.1) + its dependency repos
mkdir -p ~/franka_ros2_ws/src && cd ~/franka_ros2_ws
git clone -b humble https://github.com/frankaemika/franka_ros2.git src/franka_ros2
vcs import src < src/franka_ros2/dependency.repos --recursive --skip-existing
#    -> libfranka 0.20.4, franka_description 2.8.1, olvx_descriptions_module (main)
#    NOTE: the file is dependency.repos, not franka.repos (that mistake cost one failed build)

# 3. rosdep: the sources list on this PC was an empty file, so nothing resolved
sudo rm /etc/ros/rosdep/sources.list.d/20-default.list
sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro humble -y   # also installs pinocchio, Poco, Eigen

# 4. build only what MoveIt needs; libfranka uses BUILD_TESTS, everything else BUILD_TESTING
source ~/IMPL_Assignemnt2_FR3/bin/activate
source /opt/ros/humble/setup.bash
python -m colcon build --symlink-install --packages-up-to franka_fr3_moveit_config \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_TESTS=OFF
#    -> 16 packages, 0 failed (the stderr lines are only "unused variable" warnings)
```

No pip installs were needed. Pinocchio 4.0.0 and coal come from `ros-humble-pinocchio`.
numpy 1.26.4 and matplotlib 3.10.9 were already installed. There are two matplotlib
installs (system and `~/.local`), which print a harmless "Unable to import Axes3D" warning.

Every new terminal needs:
```bash
source ~/IMPL_Assignemnt2_FR3/bin/activate
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
```

## The project: `~/fr3_reachability/`

```bash
~/fr3_reachability/run_all.sh            # everything; --force redo sweep, --speed 0.2, --no-draw
```

This builds the model, runs the sweep, finds the boxes and draws the plot
(`reachability.png`, which opens). Then it starts the simulation and RViz, and draws box A,
then box B. Results are cached and reused while the settings stay the same. Ctrl-C closes
the simulation.

| File | Role |
|---|---|
| `robot.py` | **all settings** (pen length/radius, joint margin, table height), model, IK, collisions |
| `reachability.py` | step 1: 2 cm grid sweep per case → `results_A/B.npz` (parallel; a few minutes) |
| `max_box.py` | step 2: largest box per case, 1 cm re-check → `boxes.json`, `reachability.png` |
| `planner.py` | step 3a: plans the drawing motion; pure Python, no ROS → cached in `plan_A/B.npz` |
| `draw_box.py` | step 3b: sends the motion to the simulation, RViz markers on `/pen_drawing` |
| `draw_sim.launch.py` | Franka's MoveIt launch (fake hardware, hand) + RViz with `draw.rviz` |
| `sim_setup.sh`, `sim_position_controller.yaml`, `grip_state.py` | simulation-only fixes (below) |

Running the steps by hand:
```bash
cd ~/fr3_reachability
python reachability.py [--force]
python max_box.py [--side same|any|front|back|left|right]
ros2 launch ./draw_sim.launch.py          # terminal 1, wait for "SIM READY"
python draw_box.py --case A               # terminal 2
python draw_box.py --case B
pkill -INT -f draw_sim.launch.py          # close the simulation
```

## How the analysis works

- **Model:** the FR3 + Franka Hand URDF/SRDF from `franka_description` (made with xacro,
  `hand:=true`), loaded in Pinocchio. The fingers are frozen closed on the pen. The pen and
  the table are added as collision shapes. Collisions are checked with coal on Franka's
  collision meshes, and pairs that are always in contact are left out (Franka's SRDF, plus
  pen–hand and table–base).
- **Reachable point:** damped-least-squares IK puts the pen tip on the point (within 0.5 mm)
  with the pen pointing straight down (within about 0.1°). Spinning about the pen axis is
  free. All joints must be at least 0.02 rad inside their limits, and nothing may collide.
- **Largest box:** the largest all-reachable rectangle aligned with the robot's x/y axes,
  re-checked on a 1 cm grid and shrunk until every point passes.
- **Drawing:** the outline is followed in 2 mm IK steps, each starting from the last pose.
  The arm's spare (7th) degree of freedom keeps the joints near mid-range. Where it can't
  continue (joint limit, a jump of more than 0.15 rad, a collision), the pen is lifted
  (5/3/1.5 cm), the arm changes pose in the air, and the pen goes back down at the same
  point. Strokes may go round corners. The plan with the fewest strokes is kept. Moves
  between strokes are collision-checked and detour through free poses if needed.

## Gotchas (read before changing things)

- **The simulation needs a different controller.** Franka's `fr3_arm_controller` sends
  joint *torques*. The fake hardware has no physics, so the arm never moves, yet the
  controller still reports success. `sim_setup.sh` swaps in a position controller. **Do not
  use this on the real robot**, where Franka's stock controller is the right one.
- **The fake gripper is replaced.** Franka's fake gripper always reports the fingers 3.5 cm
  open. `grip_state.py` replaces it, in simulation only.
- **MoveIt's planner is not used.** `move_group` runs, but trajectories come from
  `planner.py` and go straight to the controller.
- **The workspace is tied to the venv.** It was built with the venv's Python, so its Python
  programs point to `~/IMPL_Assignemnt2_FR3/bin/python`. If you recreate the venv, rebuild
  the workspace.
- **Only one FR3 simulation at a time.** Two at once give duplicate nodes and "invalid
  JointState" errors. `run_all.sh` reuses a running `draw_sim`. It does not detect a plain
  `moveit.launch.py`, so close that first.
- **Don't edit `run_all.sh` while it is running.** Bash reads scripts as it goes, so an
  edit corrupts the running copy.

## Not done yet / next steps

1. Re-run `run_all.sh --force` and record the final numbers (the 40-start IK run was unfinished).
2. Put the **real board position** in. Right now the boxes are the largest anywhere on one
   side. Board corners relative to the base would let both cases be compared on exactly
   the board.
3. Model the **real tool** (pen + eraser at 90°, its holder geometry), and the eraser task
   (wider contact, strokes that cover an area).
4. Real-robot run: use Franka's controller and MoveIt (or the Cartesian path service)
   instead of `sim_setup.sh`. Check against MoveIt's own collision checking first.
