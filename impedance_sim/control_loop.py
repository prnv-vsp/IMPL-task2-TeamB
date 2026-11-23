"""The ONE control loop, used by run_sim.py and run_real.py alike.

Every 1 ms: read state -> target from plan -> impedance torques -> safety
check -> send. Any safety trip, Ctrl-C or exception ends the motion cleanly.
"""
import gc
import time

import numpy as np

import config as C
from impedance import rot_error


class Safety:
    def __init__(self, board=None, limits=C.SAFETY, u_range=C.WIPE_U, v_range=C.WIPE_V):
        self.b, self.L = board, limits
        m = limits["board_margin"]
        self.u = (u_range[0] - m, u_range[1] + m)
        self.v = (v_range[0] - m, v_range[1] + m)
        self.f_filt = 0.0
        self.alpha = C.DT / 0.02                       # 20 ms low-pass on force

    def check(self, s, pos_d, R_d, push=0.0):
        L = self.L
        if self.b is not None:
            f_n = abs(float(s.f_ext @ self.b.normal))  # sign-agnostic on purpose
            self.f_filt += self.alpha * (f_n - self.f_filt)
            if self.f_filt > L["max_force"]:
                return f"force {self.f_filt:.1f} N > {L['max_force']} N"
            u, v, h = self.b.to_board(s.ee_pos)
            if h < L["min_height"]:
                return f"pad {h * 1000:.0f} mm below board surface (calibration or tool offset wrong?)"
            if push > 0.2 and h > L["max_push_height"]:
                # the push is an open-loop force: applied in the air, the pad falls and slams the board
                return (f"asked to push {push:.1f} N but pad is {h * 1000:.0f} mm above the board "
                        "(tracking too soft: run --mode hold, add --ki / raise --gain-scale)")
            if h < L["near_board"] and not (self.u[0] <= u <= self.u[1] and self.v[0] <= v <= self.v[1]):
                return f"pad near board but outside wipe area (u={u:.3f}, v={v:.3f})"
        speed = np.linalg.norm(s.jacobian[:3] @ s.dq)
        if speed > L["max_speed"]:
            return f"pad speed {speed:.2f} m/s > {L['max_speed']}"
        err = np.linalg.norm(pos_d - s.ee_pos)
        if err > L["max_track_error"]:
            return f"tracking error {err * 1000:.0f} mm > {L['max_track_error'] * 1000:.0f} mm"
        tilt = np.degrees(np.linalg.norm(rot_error(R_d, s.ee_rot)))
        if tilt > L["max_tilt_deg"]:
            return f"tool orientation off by {tilt:.1f} deg"
        if np.linalg.norm(s.ee_pos) > L["max_reach"]:
            return f"pad {np.linalg.norm(s.ee_pos):.2f} m from base > {L['max_reach']} m"
        return None


def run(robot, plan, ctrl, board=None, spring=True, safety=None, on_tick=None, tail=0.5):
    """Returns (log dict of arrays, stop reason). reason == 'done' if completed."""
    T = plan.duration + tail
    n = int(T / C.DT) + 100
    log = {k: np.full((n, w), np.nan) if w > 1 else np.full(n, np.nan)
           for k, w in [("t", 1), ("pos", 3), ("target", 3), ("push", 1), ("f_ext", 3),
                        ("tilt", 1), ("compute_us", 1), ("q", 7), ("tau", 7)]}
    safety = safety or Safety(board)
    normal = None if board is None else board.normal
    reason, i = "done", 0

    robot.start()
    gc.disable()                                       # no GC pauses inside the 1 kHz loop
    try:
        while i < n:
            s = robot.read_state()
            t = robot.time()
            if t >= T:
                break
            c0 = time.perf_counter()
            pos_d, R_d, push = plan(t)
            tau = ctrl.compute(s, pos_d, R_d, push, normal, spring=spring)
            why = safety.check(s, pos_d, R_d, push) if spring else None
            if why:
                reason = f"SAFETY STOP at t={t:.2f}s: {why}"
                break
            compute_us = (time.perf_counter() - c0) * 1e6
            robot.send_torque(tau)

            log["t"][i], log["pos"][i], log["target"][i], log["push"][i] = t, s.ee_pos, pos_d, push
            log["f_ext"][i], log["q"][i], log["tau"][i] = s.f_ext, s.q, tau
            log["tilt"][i] = np.degrees(np.linalg.norm(rot_error(R_d, s.ee_rot)))
            log["compute_us"][i] = compute_us
            i += 1
            if on_tick is not None and on_tick(i) is False:
                reason = "stopped (viewer closed)"
                break
    except KeyboardInterrupt:
        reason = "stopped by user (Ctrl-C)"
    except Exception as e:                             # noqa: BLE001 - always finish cleanly
        reason = f"ERROR: {type(e).__name__}: {e}"
    finally:
        gc.enable()
        robot.finish()
    return {k: v[:i] for k, v in log.items()}, reason


def report(log, board=None, push_target=None):
    """Short text summary of a run."""
    lines = []
    if len(log["t"]) == 0:
        return "no samples"
    err = np.linalg.norm(log["pos"] - log["target"], axis=1) * 1000
    lines.append(f"duration {log['t'][-1]:.1f} s | tracking error mean {err.mean():.1f} mm, "
                 f"max {err.max():.1f} mm | max tilt {np.nanmax(log['tilt']):.1f} deg")
    if board is not None:
        f = np.abs(log["f_ext"] @ board.normal)
        f_avg = np.convolve(f, np.ones(20) / 20, mode="same")
        if push_target:
            w = log["push"] > 0.99 * push_target
            if w.any():
                lines.append(f"while wiping: force {f_avg[w].mean():.1f} N (asked {push_target:.0f}), "
                             f"range {f_avg[w].min():.1f}..{f_avg[w].max():.1f} N")
        lines.append(f"peak force {f_avg.max():.1f} N (20 ms avg)")
    cu = log["compute_us"]
    lines.append(f"controller compute: mean {cu.mean():.0f} us, max {cu.max():.0f} us "
                 f"(budget ~300 us of the 1 ms tick)")
    return "\n".join(lines)
