# Handoff: FR3 bring-up on the lab PC (2026-11-23) and what the UI needs

Written for whoever (or whichever Claude Code session) picks up the EraseBot UI next.
Goal: everything runs from the UI (`erasebot/`, Streamlit). No manual corner calibration, no CLI scripts
for normal use. Calibration = the camera calibration in the UI (Board mode → "Calibrate with the camera").

## Setup this was tested on

- Lab PC `tum-impl-pc2` (MSI Cubi NUC, Intel hybrid CPU: CPUs 0–3 = P-cores 5.4 GHz, 4–11 = E-cores 4.0 GHz).
- Ubuntu 22.04, kernel `PREEMPT_RT` (`/sys/kernel/realtime` = 1), `ulimit -r` 99, memlock unlimited.
- FR3 at `172.16.0.2`, `pylibfranka 0.21.3` in `erasebot/.venv`.
- Network to the robot: 0 % loss, RTT avg 0.30 ms, max 0.44 ms (1200-byte ping at 1 kHz).
- `cyclictest -p 80 -i 1000 -D 60`: max latency 27 µs. The real-time setup itself is fine.

## What went wrong, in order

1. **"cannot start at singular pose"** (`move_x.py`): the arm had been left stretched out. Cartesian motion
   generators refuse a singular start. Fix: start with the elbow clearly bent, tool pointing down.
2. **Robot moved a bit, then stopped, script printed nothing** (`run_real.py --mode hover`, the UI's loop too).
   Two problems at once:
   - The robot aborted the motion with **`communication_constraints_violation`**: the Python torque loop
     (read state → Jacobian/Coriolis → impedance → safety → send, every 1 ms) was too slow. The CPU governor
     was `powersave` on all cores and Python could run on an E-core. Controller compute alone: mean 227 µs;
     with ~0.3 ms network that leaves too little of the 1 ms cycle.
   - After the abort, `FrankaRobot.finish()` called `active.readOnce()` again → **blocks forever**. So no error
     was ever printed, the process hung, and the robot stayed in `Reflex` (every later start was rejected with
     "command not possible in the current mode ("Reflex")").
3. With `performance` governor + pinning to a P-core (`taskset -c 2`): timing fixed (compute mean 123 µs,
   max 232 µs, no communication error). Next abort: **`controller_torque_discontinuity`**: our torque rate
   limit `DTAU_MAX = 1.0 Nm/tick` is exactly the robot's limit (1000 Nm/s), no margin.
4. Gripper: `gripper.py grasp` failed (closed to 0.9 mm, `grasped: False`): the duster was not in the V of the
   printed fingers. Anything that assumes the pad is 31 mm below the TCP is wrong until the grasp succeeds.

## Already changed (commit these together with this file)

| File | Change |
|---|---|
| `impedance_sim/franka_robot.py` | `read_state`/`send_torque` mark `_failed` when libfranka raises; `finish()` then drops the handle instead of calling `readOnce()` again (that was the hang). `_as_T` validates the transform layout once, then reuses it (saves ~48 µs per tick). |
| `impedance_sim/impedance.py` | Nullspace projector uses `solve(J Jᵀ + 1e-8 I, J)` instead of `pinv(J)` (same result for full-rank J, cheaper). Checked numerically against the old version. |
| `impedance_sim/run_square.py` | New CLI test: small square above the board with the torque loop. Prints progress, a `faulthandler` watchdog dumps where it hangs, reports + clears `Reflex` with the robot's reason (`last_motion_errors`). |
| `impedance_sim/run_square_pose.py` | New CLI test: same square via the robot's own Cartesian pose control (`start_cartesian_pose_control`, JointImpedance). Python only sends poses (~18 µs/tick). **Works on the real robot.** No contact. |

Still to apply by hand in `impedance_sim/config.py` (if not done yet):

```python
DTAU_MAX = 0.5          # Nm per 1 ms tick (robot limit 1.0: keep a margin)
CONTACT_FORCE = 1.0     # N, default push. We only want ~1 N on the board for now.
```

## What the UI needs (priority order)

The UI runs the same torque loop: `erasebot/robot/worker.py` (subprocess, SCHED_FIFO 80) →
`runner.py` → `link.py` → `impedance_sim/{franka_robot,control_loop,impedance}.py`. So the fixes above
already reach the UI. Missing:

1. **Pin the robot worker to a P-core.** In `worker.py` `main()` (next to `_realtime()`), call
   `os.sched_setaffinity(0, {2})` before the control loop (make the core configurable, default 2; fall back
   silently if it fails). Log the core in the job log. Without this, Linux may put the 1 kHz loop on an E-core.
2. **CPU governor `performance`.** It resets to `powersave` on every reboot. Make `setup_realtime.sh` install
   it persistently (e.g. a small systemd oneshot unit that writes `performance` to
   `/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`). In the UI (Robot mode, "Check connection"),
   read the governor and show a clear warning if it is not `performance` on the worker's core.
3. **Show why a job stopped, and never hang.** The runner already appends `last_motion_errors`; make sure
   the UI message shows it in plain words for at least: `communication_constraints_violation` (PC too slow:
   governor/core), `controller_torque_discontinuity` (torque rate), `cartesian_reflex`/`joint_reflex`
   (collision thresholds), and recovers `Reflex` before the next job (`recover_if_needed` exists in
   `robot/pose.py`). Also show `control_command_success_rate` and the controller compute time from `report()`.
4. **Force defaults → ~1 N.** `erasebot/ui/state.py`: `erase_force` 10.0 → 1.0 (and allow 0.5 as the
   minimum in `erase_page.py`, currently 1.0); `pen_force` 3.0 → 1.0; `contracts.JobSettings.force_n`
   3.0 → 1.0. Calibration error adds force on top (≈0.2 N per mm at gain 0.5), so 1 N is only safe once the
   calibration is checked (item 6).
5. **Gripper state before eraser jobs.** Refuse to start an erase job unless the gripper reports the duster
   grasped at the expected width (`impedance_sim/gripper.py: grasp_ok`, as `run_real.py` does). Show grasp /
   open buttons and the measured width in Station mode, with the message "duster not in the V" on failure.
6. **Camera calibration + check, all in the UI.** Board mode → "Calibrate with the camera" writes
   `erasebot/config/board_calibration.yaml` (the 14:27 file from today came from there; residuals ~0.06 mm,
   but the team does not trust it yet). After calibrating, offer a one-click **check**: dry run of a small
   square 50 mm above the board (Robot mode "Dry run" already exists), so someone can measure the height with
   a ruler. No manual 4-corner touching.
7. **Home pose.** `erasebot/config/robot_home.json` currently holds `-48.85, 0.07, 3.63, -54.61, 0.1, 59.06,
   91.53` (typed earlier): upper arm vertical, elbow only ~55° bent, close to the kind of pose that gave the
   singular-pose error. Re-teach it in Robot mode ("Use the robot's current pose") above the board centre,
   elbow clearly bent, or reset to the ready pose `0, -45, 0, -135, 0, 90, 45`. Consider warning in the UI when
   joint 4 is above −30° (nearly straight elbow).
8. **Optional, if the torque loop is still marginal:** use the robot's own controller for no-contact moves
   (travel, dry runs) like `run_square_pose.py` does, and the Python torque loop only while in contact.

## Bring-up order on the robot (UI)

1. Desk: FCI on, brakes open, Franka Hand as end effector. Governor `performance`.
2. Robot mode: Check connection (should report RT kernel, governor, no Reflex).
3. Station mode: grasp the duster, confirm width ≈ 9.4 mm, grasped.
4. Board mode: Calibrate with the camera (arm guided so all 4 markers are in view, held still).
5. Robot mode: Dry run on, 50–100 mm. Drawing mode: `circle-100mm.svg` → Simulate → Draw on the robot.
   Check the height with a ruler.
6. Only then contact, 1 N, hand on the external stop.

## How to test without the robot

- `cd erasebot && .venv/bin/python -m unittest discover -s tests`
- `impedance_sim/tests/` has a fake `pylibfranka` (MuJoCo underneath): `run_real.py --fake-robot ...`.
- `python impedance_sim/run_square.py --calib erasebot/config/board_calibration.yaml --plan-only`
  prints the path without connecting.

## Notes

- One FCI client at a time: close the UI / pose monitor before CLI scripts and vice versa.
- Stop a CLI run with Ctrl-C (Ctrl-\ if stuck). **Not Ctrl-Z**: that only suspends it, and the suspended process
  keeps the robot connection.
