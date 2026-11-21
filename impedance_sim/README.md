# Impedance control test sim (FR3 + MuJoCo)

Simulated Franka FR3 wiping a flat whiteboard with Cartesian impedance control.
Used to develop and tune the controller on a laptop before running on the real
robot (lab PC with RT kernel + pylibfranka).

## Setup (once per machine)

1. Python ≥ 3.10 environment with `mujoco`, `numpy`, `matplotlib`
   (any env works: conda/micromamba, venv, …):
   ```bash
   pip install mujoco numpy matplotlib
   ```
2. FR3 model from MuJoCo Menagerie, stored **outside the repo**:
   ```bash
   mkdir -p ~/franka_models && cd ~/franka_models
   git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
   cd mujoco_menagerie && git sparse-checkout set franka_fr3
   ```
   Different location? `export FR3_MODEL_DIR=/path/to/franka_fr3`

## Run

```bash
cd impedance_sim
python run_sim.py              # 3D viewer, real time (~55 s)
python run_sim.py --headless   # no window, ~5 s
python run_sim.py --plot       # also saves logs/wipe_test.png
```

## Files

| File | What | Runs on real robot? |
|---|---|---|
| `config.py` | All numbers: board/wipe area, speeds, force, gains | ✅ same |
| `trajectory.py` | Zigzag wipe path + min-jerk timing (no path planning needed) | ✅ same |
| `impedance.py` | Cartesian impedance controller (torques) | ✅ same |
| `robot_interface.py` | Swap layer: `read_state()` / `send_torque()` | ✅ same |
| `sim_robot.py` | MuJoCo backend: FR3 + tool + board | sim only |
| `franka_robot.py` | pylibfranka backend — **untested skeleton** | to be filled in on lab PC |
| `run_sim.py` | Runs the test, prints metrics, plots | sim only |

## Current results (`--headless`)

- Tracking error ≈ 5 mm mean
- Wiping force ≈ 9.8 N mean for a 10 N target (20 ms averaged)
- Peak force ≈ 19 N (touchdown is slow + force ramped while standing still)

## Things learned while tuning (relevant for the real robot too)

- **Joint friction** makes soft impedance springs stall ~1–2 cm off target →
  small capped integral term on position error. It bleeds off along z while
  pushing so only the commanded force presses on the board.
- **Touch down slowly with zero force, then ramp force while standing still.**
  Ramping force in the air caused a 50–150 N impact.
- **High rotational stiffness** (150 Nm/rad) keeps the pad flat; friction otherwise tilts it ~5°.
- **Known:** force dips briefly at stripe corners (pad reverses direction).
- Raw MuJoCo contact force flickers every 1 ms; compare the 20 ms average
  (the real FR3's `O_F_ext_hat_K` is an estimate, not a raw sensor).

## Model assumptions to check on the real setup

- Board lies flat at robot base height; centre at (0.50, 0.0) m. **Measure the real one.**
- Tool modelled as flange-mounted, 89 mm long, 54×54 mm pad (from `documents/wiping_tool.stl`).
  If it's actually held by the Franka Hand, adjust `TOOL_LENGTH` and the tool mass.
- Pad friction 0.3 is a guess.
