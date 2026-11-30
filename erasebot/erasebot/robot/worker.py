"""Real-robot jobs in their own process.

Pranav's 1 kHz control loop must not run as a thread of the web server: libfranka raises the control thread to
real-time priority, and with Python's global lock the UI then freezes (greyed-out page). So the UI starts

    python -m erasebot.robot.worker            (ProcessRunner, below)

and talks to it over pipes:
    stdin  : the job (one line, pickled + base64), then "stop" to end the motion cleanly
    stdout : "STATUS <json>" ~10 times a second, at the end "RESULT <pickled+base64>" (touch results)
The loop runs in the worker's main thread with real-time priority if allowed. A crash of the worker never takes
the UI down; ProcessRunner then reports an error with the last lines of its stderr.

ERASEBOT_FAKE_FRANKA=1 makes the worker use Pranav's fake pylibfranka (MuJoCo underneath): the real-robot path
end to end without a robot (tests).
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import subprocess
import sys
import threading
import time
from dataclasses import asdict

from ..contracts import Job, RunStatus

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATUS_EVERY_S = 0.1


def _encode(obj) -> str:
    return base64.b64encode(pickle.dumps(obj)).decode()


def _decode(text: str):
    return pickle.loads(base64.b64decode(text))


# ---------------------------------------------------------------- UI side
class ProcessRunner:
    """contracts.Runner for the real robot: every job in a fresh worker process."""

    backend = "real"

    def __init__(self):
        self._lock = threading.Lock()
        self._status = RunStatus()
        self._proc: subprocess.Popen | None = None
        self._stderr: list[str] = []
        self.result = None

    def start(self, job: Job) -> None:
        with self._lock:
            if self._status.state == "running":
                raise RuntimeError("A job is already running.")
        from . import link
        link.core()
        link.franka_robot_class()                     # fail early here if pylibfranka is missing
        if job.settings.extra.get("mode") not in ("relative_square", "home", "pick"):     # these need no board
            link.board_for(job.board, "real")
        from .pose import MONITOR                     # one FCI client at a time: end the read-only pose view
        MONITOR.stop()
        env = dict(os.environ)
        self.result, self._stderr = None, []
        with self._lock:
            self._status = RunStatus(state="running", message="starting the robot process (loading Python)",
                                     log=[f"start {job.name}"])
        self._proc = subprocess.Popen([sys.executable, "-m", "erasebot.robot.worker"], cwd=PACKAGE_ROOT, env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, bufsize=1)
        self._proc.stdin.write(_encode(job) + "\n")
        self._proc.stdin.flush()
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        for line in self._proc.stdout:
            if line.startswith("STATUS "):
                d = json.loads(line[7:])
                with self._lock:
                    self._status = RunStatus(**{**d, "tool_xy_mm": tuple(d["tool_xy_mm"]) if d["tool_xy_mm"] else None,
                                                "forces": [tuple(f) for f in d["forces"]]})
            elif line.startswith("RESULT "):
                self.result = _decode(line[7:].strip())
        code = self._proc.wait()
        with self._lock:
            if self._status.state == "running":         # the worker died without a final status
                tail = " | ".join(self._stderr[-3:]) or f"exit code {code}"
                self._status.state, self._status.message = "error", f"robot process ended: {tail}"

    def _read_stderr(self):
        for line in self._proc.stderr:
            self._stderr.append(line.rstrip())
            del self._stderr[:-50]

    def status(self) -> RunStatus:
        with self._lock:
            from dataclasses import replace
            return replace(self._status, log=list(self._status.log), forces=list(self._status.forces))

    def stop(self) -> None:
        p = self._proc
        if p is None or p.poll() is not None:
            return
        try:
            p.stdin.write("stop\n")
            p.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        # if the worker does not finish the motion by itself, end it hard (libfranka then stops the robot)
        threading.Thread(target=self._kill_later, args=(p,), daemon=True).start()

    @staticmethod
    def _kill_later(p, after_s=5.0):
        try:
            p.wait(timeout=after_s)
        except subprocess.TimeoutExpired:
            p.terminate()

    def sim_view(self):
        return None


# ---------------------------------------------------------------- worker side
def _realtime():
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80))
        return "SCHED_FIFO 80"
    except (PermissionError, AttributeError, OSError) as e:
        return f"normal priority ({type(e).__name__})"


def main():
    sys.path.insert(0, PACKAGE_ROOT)
    if os.environ.get("ERASEBOT_FAKE_FRANKA"):
        from erasebot.robot import link
        sys.path.insert(0, str(link.IMPEDANCE_DIR / "tests" / "fake_pylibfranka"))
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")                  # tiny matrices: threads only add jitter (Pranav)
    from erasebot.robot.runner import ImpedanceRunner
    from erasebot.version import code_version
    job = _decode(sys.stdin.readline().strip())
    runner = ImpedanceRunner("real")
    out_lock = threading.Lock()

    def emit(prefix, text):
        with out_lock:
            sys.stdout.write(f"{prefix} {text}\n")
            sys.stdout.flush()

    def send_status():
        s = asdict(runner.status())
        emit("STATUS", json.dumps(s, default=float))

    def reporter():
        while True:
            send_status()
            time.sleep(STATUS_EVERY_S)

    def listen():
        for line in sys.stdin:
            if line.strip() == "stop":
                runner.stop()
        runner.stop()                                  # the UI went away: end the motion cleanly

    from erasebot.robot import system
    core = system.pick_core(job.settings.extra.get("cpu_core"))
    pinned = system.pin(core)                          # Yash: E-core + powersave governor -> loop too slow
    facts, warnings = system.report(core)
    runner._status = RunStatus(state="running", message="connecting to the robot",
                               log=[f"start {job.name}", f"code: {code_version()} ({PACKAGE_ROOT})",
                                    f"robot process: {_realtime()}, {pinned}",
                                    "PC: " + ", ".join(facts)] + [f"WARNING: {w}" for w in warnings])
    threading.Thread(target=reporter, daemon=True).start()
    threading.Thread(target=listen, daemon=True).start()
    runner._run(job)                                   # the 1 kHz loop, in this process's main thread
    if runner.result is not None:
        emit("RESULT", _encode(runner.result))
    send_status()


if __name__ == "__main__":
    main()
