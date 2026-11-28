"""Live 6-axis force display: the force and torque of the tool tip (pen tip, duster pad) on the board.

Source: the FR3's external wrench estimate O_F_ext_hat_K (from its joint torque sensors; the FR3 has no
wrist force sensor), base frame, torque about the end effector (Desk: Franka Hand TCP). Here:
  * the torque is moved to the tool tip,  M_tip = M_EE - (tip - EE) x F
  * and the sign flipped: O_F_ext_hat_K is what the world does to the robot; shown is what the tip
    does to the board (pressing down on a level board: Fz < 0).
On the real robot check that sign once: press the pen on the board, Fz must go negative.

    disp = ForceDisplay(tip_offset=0.150, normal=n)     # tip this far along the EE z axis [m]
    arm.monitors.append(disp)                           # tcp_calibration.FrankaArm: called every 1 kHz tick
    ...
    disp.close()

The window runs in its own process (matplotlib, ~10 Hz); the 1 kHz loop only drops a sample into a
queue every 10 ms and never waits. log=<path.csv> also writes every sample.
"""
import multiprocessing as mp
import queue
import time

import numpy as np

AXES = ('Fx [N]', 'Fy [N]', 'Fz [N]', 'Tx [Nm]', 'Ty [Nm]', 'Tz [Nm]')


class ForceDisplay:
    def __init__(self, tip_offset, normal=None, title='Pen tip on the board', window_s=10.0, rate_hz=100.0,
                 log=None):
        self.tip, self.every, self.k, self.t0 = float(tip_offset), max(1, round(1000 / rate_hz)), 0, None
        ctx = mp.get_context('spawn')                     # no fork: the parent holds MuJoCo / OpenGL state
        self.q = ctx.Queue(maxsize=5000)
        self.q.cancel_join_thread()                       # never block this program's exit on the queue
        self.proc = ctx.Process(target=_window, args=(self.q, title, window_s,
                                                      None if normal is None else list(map(float, normal))),
                                daemon=True)
        self.proc.start()
        self.log = open(log, 'w') if log else None
        if self.log:
            self.log.write('t_s,' + ','.join(a.split()[0] for a in AXES) + ',F_normal_N\n')
        self.n = None if normal is None else np.asarray(normal, float)

    def __call__(self, state):
        self.k += 1
        if self.k % self.every:
            return
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        T = np.array(state.O_T_EE, float).reshape(4, 4, order='F')
        w = np.array(state.O_F_ext_hat_K, float)
        F, M = w[:3], w[3:]
        M_tip = M - np.cross(T[:3, 2] * self.tip, F)      # about the tip
        sample = np.concatenate([-F, -M_tip])             # the tip on the board
        t = now - self.t0
        try:
            self.q.put_nowait((t, sample))
        except queue.Full:
            pass
        if self.log:
            fn = '' if self.n is None else f'{-(sample[:3] @ self.n):.3f}'
            self.log.write(f'{t:.3f},' + ','.join(f'{v:.4f}' for v in sample) + f',{fn}\n')

    def close(self, keep_open=False):
        """Stop feeding the window. keep_open: leave it on screen until the user closes it."""
        if self.log:
            self.log.close()
            self.log = None
        try:
            self.q.put_nowait(('keep' if keep_open else None, None))
        except queue.Full:
            pass
        if not keep_open:
            self.proc.join(timeout=2)
            if self.proc.is_alive():
                self.proc.terminate()


def _window(q, title, window_s, normal):
    import matplotlib
    matplotlib.use('TkAgg')                               # Qt clashes with the Qt that opencv-python brings
    import matplotlib.pyplot as plt
    matplotlib.rcParams['toolbar'] = 'None'
    n = None if normal is None else np.asarray(normal, float)
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    fig.canvas.manager.set_window_title(f'Force: {title}')
    lines, ts, data = [], [], [[] for _ in AXES]
    for ax, name, col in zip(axs.flat, AXES, ['tab:red', 'tab:green', 'tab:blue'] * 2):
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3)
        lines.append(ax.plot([], [], color=col, lw=1.2)[0])
    for ax in axs[1]:
        ax.set_xlabel('time [s]')
    head = fig.suptitle(title)
    fig.tight_layout()
    plt.show(block=False)
    running = True
    while plt.fignum_exists(fig.number):
        got = False
        while True:
            try:
                t, s = q.get_nowait()
            except queue.Empty:
                break
            if s is None:                                  # close (or 'keep': stop updating, stay open)
                running = t == 'keep'
                if not running:
                    plt.close(fig)
                    return
                head.set_text(head.get_text() + '   (finished)')
                break
            got = True
            ts.append(t)
            for d, v in zip(data, s):
                d.append(v)
        if got:
            while ts and ts[-1] - ts[0] > window_s:
                ts.pop(0)
                for d in data:
                    d.pop(0)
            for ax, line, d, name in zip(axs.flat, lines, data, AXES):
                line.set_data(ts, d)
                ax.set_xlim(max(0.0, ts[-1] - window_s), max(window_s, ts[-1]))
                lo, hi = min(d), max(d)
                pad = max(0.1 * (hi - lo), 0.2 if 'N]' in name and 'Nm' not in name else 0.02)
                ax.set_ylim(lo - pad, hi + pad)
                ax.set_title(f'{name}  {d[-1]:+.2f}', fontsize=10)
            fn = '' if n is None else f'   force along the board normal {-(np.array([d[-1] for d in data[:3]]) @ n):+.2f} N'
            head.set_text(f'{title}{fn}')
        plt.pause(0.1)
