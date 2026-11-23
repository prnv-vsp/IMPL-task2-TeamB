"""MuJoCo's own 3D window for the simulation, as a separate program.

MuJoCo's window (GLFW) must not be driven from a worker thread of the app (it crashes the process when it closes),
and multiprocessing would re-import Streamlit. So the window is its own small program:

    python -m erasebot.robot.sim_window        (started by SimWindow, reads stdin)

First line on stdin: {"T": 4x4, "corners": 4x3 | null, "q0": [7]} (JSON) -> it builds the same model.
Then one line per update: the joint positions (JSON list). An empty line or EOF closes it.
A crash or a closed window never touches the app.
"""
from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time

import numpy as np

SEND_EVERY_S = 1 / 60
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SimWindow:
    """Parent side: start the window program and stream joint positions to it."""

    def __init__(self, board, q0):
        self._proc = subprocess.Popen([sys.executable, "-m", "erasebot.robot.sim_window"], cwd=PACKAGE_ROOT,
                                      stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      text=True, bufsize=1)
        corners = None if board.corners is None else np.asarray(board.corners, float).tolist()
        self._write(json.dumps({"T": np.asarray(board.T, float).tolist(), "corners": corners,
                                "q0": np.asarray(q0, float).tolist()}))
        self._last = 0.0

    def _write(self, line):
        try:
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def is_running(self) -> bool:
        return self._proc.poll() is None

    def send(self, qpos):
        now = time.perf_counter()
        if now - self._last >= SEND_EVERY_S and self.is_running():
            self._last = now
            self._write(json.dumps(np.round(np.asarray(qpos, float), 6).tolist()))

    def close(self, keep_open: bool = False):
        """keep_open: leave the window on the final pose; it closes when the user closes it."""
        if keep_open:
            return
        self._write("")
        try:
            self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._proc.terminate()


def main():
    """Child side."""
    sys.path.insert(0, PACKAGE_ROOT)
    from erasebot.robot import link
    setup = json.loads(sys.stdin.readline())
    _, Board, *_ = link.core()
    robot = link.sim_robot_class()(Board(np.asarray(setup["T"]), setup["corners"]), q0=np.asarray(setup["q0"]))
    import mujoco
    import mujoco.viewer
    fd = sys.stdin.fileno()
    buf = ""
    with mujoco.viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False) as v:
        open_input = True
        while v.is_running():
            q = None
            while open_input and select.select([fd], [], [], 0)[0]:
                chunk = os.read(fd, 65536).decode()
                if not chunk:                            # the app closed the pipe: keep showing the last pose
                    open_input = False
                    break
                buf += chunk
                *lines, buf = buf.split("\n")
                for line in lines:
                    if not line.strip():
                        os._exit(0)                      # asked to close
                    q = line
            if q is not None:
                vals = json.loads(q)
                robot.data.qpos[:len(vals)] = vals
                mujoco.mj_forward(robot.model, robot.data)
            v.sync()
            time.sleep(0.01)
    os._exit(0)                                          # skip GLFW's teardown at exit (it can crash)


if __name__ == "__main__":
    main()
