# run_square.py changes (2026-11-23) and how to bring them into the GUI

The square test on the real FR3 improved after these changes. This note lists what changed and what still has to be
done in the EraseBot GUI (`erasebot/`) to get the same behaviour there. **Nothing in the GUI has been changed yet.**

## What changed

### `franka_robot.py` (shared: the GUI uses this file too, so these already apply there)
| Change | Why |
|---|---|
| `finish()` sends the **last torque** with `motion_finished = True` instead of zeros (`_last_tau`, stored in `send_torque`). | Jumping to 0 Nm in one tick caused a `controller_torque_discontinuity` reflex at the end of a run. |
| `_as_T` remembers the transform layout after the first call and skips the checks afterwards. | Less compute per 1 ms tick. |

### `run_square.py` (CLI only)
| New option | Default | What it does |
|---|---|---|
| `--rot-gain-scale` | 1.0 | Rotational stiffness scale (× `K_ROT` = 150 Nm/rad). Before this it was fixed at 1.0. |
| `--settle` | 1.5 s | Holds the last point this long before finishing (passed to `control_loop.run(..., tail=...)`). Soft gains settle slowly; the old 0.5 s ended the run while the arm was still moving. |
| `--relative` | off | Square in the horizontal plane at the **current** height and orientation, starting where the arm is (+x, then +y in the base frame). Needs no board or calibration. Refuses if the square goes beyond `SAFETY["max_reach"]`. |

`--calib` is now only required without `--relative`. Logs from a relative run are saved as `mode="square_relative"`
(no plot, since there is no board).

Example:
```bash
python run_square.py --ip 172.16.0.2 --relative --size 0.10 --speed 0.10 --gain-scale 0.5 --rot-gain-scale 1.0 --settle 1.5
```

## To do in the GUI

1. **Rotational stiffness slider.**
   - `erasebot/erasebot/ui/state.py`: add `"real_rot_gain_scale": 1.0` to the defaults (line ~33) and to `SETUP_FIELDS` (line ~43).
   - `erasebot/erasebot/ui/robot_page.py`: add a slider in the "Real robot controller (bring-up)" expander, next to
     "Stiffness scale" (e.g. 0.2–1.5, step 0.1).
   - Pass it in the job's `extra` dict next to `real_gain_scale` in `drawing_page.py` (~315), `erase_page.py` (~93),
     `board_page.py` (~292).
   - `erasebot/erasebot/robot/runner.py` (~143): use
     `rot_gain_scale=float(st.extra.get("real_rot_gain_scale", config.REAL["rot_gain_scale"]))` instead of the fixed config value.

2. **Settle time at the end.**
   - Add `"real_settle_s": 1.5` (state defaults + `SETUP_FIELDS`), a number input in the same expander, pass it in `extra`.
   - `runner.py` (~215): `run(tap, plan, ctrl, board, safety=safety, on_tick=on_tick, tail=settle)`.
     Today the GUI uses `run()`'s default `tail=0.5`.

3. **Relative square test (optional, for testing without a calibration).**
   - A "Test square (no board)" button in Robot mode with size and speed inputs, running `relative_plan()` from
     `run_square.py` through the normal worker/runner path with `board=None`.
   - Keep the reach check, and show the planned corners before starting (the CLI prints them and asks for "yes").

## Also from the bring-up (not done yet)
- Pin the robot worker to a P-core: `os.sched_setaffinity(0, {2})` in `erasebot/erasebot/robot/worker.py` `main()`
  (the CLI does this with `taskset -c 2`).
- Lower default forces to ~1 N: `pen_force` 3.0 and `erase_force` 10.0 in `state.py`, `force_n` in `contracts.py`.
