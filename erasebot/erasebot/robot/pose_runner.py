"""Position control like the drawing assignment (DrawBot): the robot's OWN Cartesian pose controller follows our path.

DrawBot sent fixed poses to the UR5e; the pen was moved a fixed press depth into the board and the spring in the pen
holder made the contact force. Here the same: libfranka start_cartesian_pose_control(CartesianImpedance) gets the
tool pose every 1 ms from the plan (erasebot.robot.plans, no push force, target `press depth` below the surface,
corners rounded with a speed profile so the commanded velocity never jumps: plans.SmoothPath; or, selectable, a
stop at every point). Franka's controller tracks it stiffly with its own friction handling: the arm does not
hang behind the target like our soft impedance spring, and there is no stick-slip.

Safety: the force along the board normal is watched (minus its in-air value); above `max_force`, or on a stop
request, the path is slowed down smoothly to a standstill (a jump in the commanded velocity would be a reflex) and
the motion ends there.
"""
from __future__ import annotations

import numpy as np

STOP_S = 0.3               # s to slow the path down to a standstill
BASELINE_S = 0.3           # s: the force over the first 0.3 s (arm in the air) is the in-air value


class ContactForceLimiter:
    """Force control for the eraser in position control. The plan puts the tool a fixed depth below the calibrated
    plane; the force is whatever that depth costs (eraser: stiff, a tissue: soft), so a plane a little off gives far
    too much force or almost none (0.3 N measured on the FR3). This moves the commanded pose along the board normal
    by z so the force while wiping is `target` (z > 0: lifted, z < 0: pressed deeper than planned):
        wiping (plan below the surface):   dz_ref/dt = gain * (f - target), deeper at most down_rate, z_ref >= -max_down
        near the board (plan 0..air_h above it, landing / moving between strokes): only lifting (z_ref >= 0); a
            z_ref below 0 from the stroke before comes back to 0
        well clear (plan above air_h): the in-air force is learnt (the zero of f), z_ref relaxes to 0
    The offset z follows z_ref through a critically damped 2nd-order filter (omega): velocity and acceleration stay
    continuous (jerk <~ omega^2 * max_rate) and z never overshoots z_ref.
    f = the arm's force estimate along the normal, low-pass filtered, minus the in-air value learnt up there
    (air_h well above the board: a first version learnt the zero 3 mm above the plane and took a contact for it)."""

    def __init__(self, height, normal, target, gain=0.004, max_rate=0.040, down_rate=0.005, omega=50.0,
                 max_up=0.015, max_down=0.010, air_h=0.020, tau_air=0.3, f_tau=0.02, air_contact_n=3.0):
        self.height, self.n, self.target = height, np.asarray(normal, float), float(target)
        self.gain, self.max_rate, self.down_rate, self.omega = gain, max_rate, down_rate, omega
        self.max_up, self.max_down, self.air_h, self.tau_air, self.f_tau = max_up, max_down, air_h, tau_air, f_tau
        self.air_contact_n = air_contact_n
        self.z_ref = self.z = self.v = 0.0
        self.f_filt = self.f_air = None
        self.f = 0.0                                        # force above the in-air value (N)
        self.z_max = self.z_min = 0.0
        self._wipe_f, self._wipe_n = 0.0, 0

    @property
    def limit(self):                                        # (older name)
        return self.target

    @property
    def wipe_force_mean(self) -> float:
        """Mean force while wiping (plan below the surface), N."""
        return self._wipe_f / self._wipe_n if self._wipe_n else 0.0

    def __call__(self, pos_cmd, f_n, dt):
        a = min(dt / self.f_tau, 1.0)
        self.f_filt = f_n if self.f_filt is None else self.f_filt + a * (f_n - self.f_filt)
        h = self.height(pos_cmd)
        lo = 0.0
        touching_early = (h > self.air_h and self.f_air is not None
                          and self.f_filt - self.f_air > self.air_contact_n)       # the board met far above the plan
        if h > self.air_h and not touching_early:          # well clear: learn the zero, come back to the plan
            b = min(dt / 0.2, 1.0)
            self.f_air = self.f_filt if self.f_air is None else self.f_air + b * (self.f_filt - self.f_air)
            rate = -self.z_ref / self.tau_air
            lo = min(self.z_ref, 0.0)
        else:
            self.f = self.f_filt - (self.f_air if self.f_air is not None else self.f_filt)
            rate = self.gain * (self.f - self.target)
            if h < 0.0:                                     # wiping: regulate both ways
                rate = max(rate, -self.down_rate)
                lo = -self.max_down
                self._wipe_f += self.f
                self._wipe_n += 1
            elif self.z_ref < 0.0:                          # near the board, not wiping: back up to the plan
                rate = max(rate, -self.z_ref / self.tau_air)
                lo = self.z_ref
        rate = float(np.clip(rate, -self.max_rate, self.max_rate))
        self.z_ref = float(np.clip(self.z_ref + rate * dt, lo, self.max_up))
        w = self.omega
        acc = w * w * (self.z_ref - self.z) - 2.0 * w * self.v
        self.v += acc * dt
        self.z += self.v * dt
        self.z_max, self.z_min = max(self.z_max, self.z), min(self.z_min, self.z)
        return self.n * self.z


def as_T(flat) -> np.ndarray:
    return np.asarray(flat, float).ravel().reshape(4, 4, order="F")        # libfranka: column-major


def to_flat(T: np.ndarray) -> list:
    return np.asarray(T, float).reshape(-1, order="F").tolist()


class TimeScaler:
    """Plan time that normally runs with the clock and slows down smoothly to a stop on request."""

    def __init__(self, duration: float):
        self.duration, self.tau, self.rate, self.t_stop = float(duration), 0.0, 1.0, None

    def stop(self, t):
        if self.t_stop is None:
            self.t_stop = t

    def step(self, t, dt) -> tuple[float, bool]:
        if self.t_stop is not None:
            x = min((t - self.t_stop) / STOP_S, 1.0)
            self.rate = 0.5 * (1.0 + np.cos(np.pi * x))
        self.tau = min(self.tau + self.rate * dt, self.duration)
        done = self.tau >= self.duration or (self.t_stop is not None and self.rate <= 0.0)
        return self.tau, done


def run_pose_control(ctrl_start, plan, normal, max_force, stop_requested, on_status=None, settle_s=0.5,
                     observe=None, finished=None, force_check=None, limiter=None):
    """Execute `plan` (plan(t) -> pos, R, push) through a Cartesian pose control session.

    ctrl_start(): starts the session, returns the libfranka control object (readOnce / writeOnce).
    normal: board normal (base frame) for the force check, or None.
    stop_requested(): True when the user wants to stop.
    on_status(t, plan_t, state, f_normal, stopping): called every 20 ticks.
    observe(plan_t, tool_pos, f_normal_raw): every tick, before the command (a plan that reacts to the force, e.g.
    touch.TouchPlan); finished(): True ends the motion there (the plan must be at rest then).
    force_check(plan_t, f_normal_raw) -> None, or the reason to stop (text); replaces the check of max_force against
    the value of the first 0.3 s.
    limiter: a ContactForceLimiter; it moves the commanded pose along the normal (eraser force control).
    Returns (reason, log dict with t, pos, target, f).
    """
    import pylibfranka as plf
    clock = TimeScaler(plan.duration + settle_s)
    ctrl = ctrl_start()
    t, i, reason = 0.0, 0, "done"
    base, air = None, []
    log = {"t": [], "pos": [], "target": [], "f": []}
    n = np.asarray(normal, float) if normal is not None else None
    while True:
        state, period = ctrl.readOnce()
        dt = period.to_sec()
        t += dt
        F = np.asarray(state.O_F_ext_hat_K, float).ravel()[:3]
        f_n = abs(float(F @ n)) if n is not None else float(np.linalg.norm(F))
        if base is None:
            air.append(f_n)
            if t >= BASELINE_S:
                base = float(np.median(air))
        f_rel = f_n - (base if base is not None else (np.median(air) if air else 0.0))
        if clock.t_stop is None:
            if stop_requested():
                reason = "stopped by the user"
                clock.stop(t)
            else:
                if force_check is not None:
                    why = force_check(clock.tau, f_n)
                    if why:
                        reason = f"FORCE STOP: {why}"
                        clock.stop(t)
                elif base is not None and f_rel > max_force:
                    reason = f"FORCE STOP: {f_rel:.1f} N along the board normal > {max_force:g} N"
                    clock.stop(t)
        if observe is not None:
            observe(clock.tau, as_T(state.O_T_EE)[:3, 3], f_n)
        tau, done = clock.step(t, dt)
        if finished is not None and finished():
            done = True
        pos, R, _ = plan(min(tau, plan.duration))
        if limiter is not None:
            pos = pos + limiter(pos, f_n, dt)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pos
        cmd = plf.CartesianPose(to_flat(T))
        cmd.motion_finished = done
        ctrl.writeOnce(cmd)
        if i % 20 == 0:
            Tm = as_T(state.O_T_EE)
            log["t"].append(t), log["pos"].append(Tm[:3, 3].copy()), log["target"].append(pos.copy())
            log["f"].append(f_rel)
            if on_status is not None:
                on_status(t, tau, Tm, f_rel, clock.t_stop is not None)
        i += 1
        if done:
            break
    return reason, {k: np.asarray(v) for k, v in log.items()}
