"""Is this PC ready for the 1 kHz loop? Kernel, real-time permissions, CPU governor, which core the loop runs on.

Yash's bring-up (HANDOFF_robot_bringup.md): on the lab PC the loop broke off with communication_constraints_violation
while the CPU governor was 'powersave' and Linux could put the loop on a slow E-core. With the governor on
'performance' and the robot process pinned to a P-core it ran clean. setup_realtime.sh sets the governor for good.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CORE = 2            # a P-core on the lab PC (MSI Cubi: CPUs 0-3 = P-cores)
CPU = Path("/sys/devices/system/cpu")


def governor(core: int) -> str | None:
    try:
        return (CPU / f"cpu{core}" / "cpufreq" / "scaling_governor").read_text().strip()
    except OSError:
        return None


def max_khz(core: int) -> int | None:
    try:
        return int((CPU / f"cpu{core}" / "cpufreq" / "cpuinfo_max_freq").read_text())
    except (OSError, ValueError):
        return None


def fast_cores() -> list[int]:
    """Cores with the highest max clock (the P-cores on a hybrid Intel CPU); all cores if unknown."""
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    clocks = {c: max_khz(c) for c in cores}
    if not any(clocks.values()):
        return cores
    top = max(v for v in clocks.values() if v)
    return [c for c, v in clocks.items() if v and v >= 0.95 * top]


def pick_core(wanted: int | None = None) -> int | None:
    """The core for the robot process: `wanted` (or ERASEBOT_CPU, or 2) if it exists and is a fast core."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = os.sched_getaffinity(0)
    env = os.environ.get("ERASEBOT_CPU")
    core = wanted if wanted is not None else int(env) if env and env.isdigit() else DEFAULT_CORE
    fast = fast_cores()
    if core not in allowed or core not in fast:
        core = fast[min(2, len(fast) - 1)] if fast else None
    return core


def pin(core: int | None) -> str:
    """Pin this process to `core`. Returns a line for the job log."""
    if core is None:
        return "not pinned to a core"
    try:
        os.sched_setaffinity(0, {core})
        return f"pinned to CPU {core} (governor {governor(core) or '?'}, max {(max_khz(core) or 0) / 1e6:.1f} GHz)"
    except OSError as exc:
        return f"could not pin to CPU {core}: {exc}"


def report(core: int | None = None) -> tuple[list[str], list[str]]:
    """(facts, warnings) about the real-time setup of this PC, for the UI and the job log."""
    facts, warn = [], []
    rt = "PREEMPT_RT" in os.uname().version
    facts.append(f"kernel {'PREEMPT_RT' if rt else 'not real-time'}")
    if not rt:
        warn.append("No real-time kernel: the 1 kHz loop may break off (use the lab PC).")
    try:
        import resource
        rtprio = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    except (ImportError, OSError):
        rtprio = 0
    facts.append(f"rtprio limit {rtprio}")
    if rtprio <= 0:
        warn.append("No real-time priority allowed (ulimit -r = 0): run  sudo ./setup_realtime.sh  and log in again.")
    core = pick_core(core) if core is None else core
    gov = governor(core) if core is not None else None
    facts.append(f"loop core {core} ({'governor ' + gov if gov else 'governor unknown'})")
    if gov and gov != "performance":
        warn.append(f"CPU governor on core {core} is '{gov}', not 'performance': the loop can be too slow "
                    "(communication_constraints_violation). Fix for good:  sudo ./setup_realtime.sh")
    fast = fast_cores()
    if core is not None and fast and core not in fast:
        warn.append(f"Core {core} is not one of the fast cores {fast}.")
    return facts, warn
