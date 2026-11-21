"""Run the wiping test in MuJoCo.

    python run_sim.py              # with 3D viewer, real-time
    python run_sim.py --headless   # no window, as fast as possible
    python run_sim.py --plot       # also save logs/wipe_test.png
"""
import argparse
import time
from pathlib import Path

import numpy as np

import config as C
from impedance import CartesianImpedance
from sim_robot import MuJoCoRobot
from trajectory import wipe_trajectory

LOG_DIR = Path(__file__).parent / "logs"


def smooth(x, ms=20):
    """Raw MuJoCo contact force flickers at 1 ms; the real FR3's external
    force estimate is smoothed, so compare against a ~20 ms moving average."""
    return np.convolve(x, np.ones(ms) / ms, mode="same")


def run(headless: bool):
    robot = MuJoCoRobot()
    ctrl = CartesianImpedance()

    s0 = robot.read_state()
    R_des = s0.ee_rot.copy()               # keep the start orientation (tool down)
    traj = wipe_trajectory(s0.ee_pos)
    print(f"Trajectory: {len(traj.segments)} segments, {traj.duration:.1f} s")

    viewer = None
    if not headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)

    log = []
    t_wall0 = time.perf_counter()
    while robot.time() < traj.duration + 1.0:
        s = robot.read_state()
        pos_des, f_des = traj.sample(robot.time())
        tau = ctrl.compute(s, pos_des, R_des, force_des=np.array([0, 0, -f_des]))
        robot.send_torque(tau)

        log.append([robot.time(), *s.ee_pos, *pos_des, f_des,
                    robot.board_contact_force()])

        if viewer is not None:
            if not viewer.is_running():
                break
            if len(log) % 16 == 0:             # ~60 fps
                viewer.sync()
                lag = robot.time() - (time.perf_counter() - t_wall0)
                if lag > 0:
                    time.sleep(lag)
    if viewer is not None:
        viewer.close()
    return np.array(log)


def report(log):
    t, pos, des, f_des = log[:, 0], log[:, 1:4], log[:, 4:7], log[:, 7]
    f_meas = smooth(log[:, 8])
    err = np.linalg.norm(pos - des, axis=1) * 1000
    wiping = f_des > 0.99 * C.CONTACT_FORCE
    print(f"Tracking error   mean {err.mean():.1f} mm, max {err.max():.1f} mm")
    if wiping.any():
        fw = f_meas[wiping]
        xy_err = np.linalg.norm((pos - des)[wiping, :2], axis=1) * 1000
        print(f"While wiping     force mean {fw.mean():.1f} N (target "
              f"{C.CONTACT_FORCE:.0f}), std {fw.std():.1f}, min {fw.min():.1f}, max {fw.max():.1f}")
        print(f"                 in-plane error mean {xy_err.mean():.1f} mm")
    print(f"Peak force overall {f_meas.max():.1f} N (incl. touchdown)")


def plot(log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log[:, 0]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for i, n in enumerate("xyz"):
        ax[0 if i < 2 else 1].plot(t, log[:, 1 + i], label=f"{n} actual")
        ax[0 if i < 2 else 1].plot(t, log[:, 4 + i], "--", label=f"{n} desired")
    ax[0].set_ylabel("x, y (m)")
    ax[1].set_ylabel("z (m)")
    ax[2].plot(t, log[:, 7], "--", label="desired")
    ax[2].plot(t, log[:, 8], color="0.85", lw=0.5, label="raw contact (1 ms)")
    ax[2].plot(t, smooth(log[:, 8]), label="measured, 20 ms avg")
    ax[2].set_ylabel("normal force (N)")
    ax[2].set_xlabel("time (s)")
    for a in ax:
        a.legend(loc="upper right", fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    LOG_DIR.mkdir(exist_ok=True)
    out = LOG_DIR / "wipe_test.png"
    fig.savefig(out, dpi=110)
    print(f"Plot saved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--headless", action="store_true")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    log = run(a.headless)
    report(log)
    if a.plot:
        plot(log)
