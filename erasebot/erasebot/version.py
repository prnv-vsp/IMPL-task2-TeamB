"""Which code runs: branch and commit of this checkout (shown in the UI and in every robot job log), so an app
still running old code is seen at once."""
from __future__ import annotations

import functools
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # the repository


@functools.lru_cache(maxsize=1)
def code_version() -> str:
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=5).stdout.strip()
    try:
        branch = git("rev-parse", "--abbrev-ref", "HEAD") or "?"
        commit = git("log", "-1", "--format=%h %cd", "--date=format:%Y-%m-%d %H:%M") or "?"
        dirty = " + local changes" if git("status", "--porcelain", "--untracked-files=no") else ""
        return f"{branch} {commit}{dirty}"
    except (OSError, subprocess.SubprocessError):
        return "unknown (no git)"
