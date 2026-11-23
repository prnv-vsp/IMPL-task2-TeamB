"""Plot a run log (sim or real). Also usable standalone:
    python plotting.py logs/real_wipe_20261123-101500.npz
"""
import sys
from pathlib import Path

import numpy as np


def plot(log, board, out, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log["t"]
    h = np.array([board.height(p) for p in log["pos"]]) * 1000
    h_d = np.array([board.height(p) for p in log["target"]]) * 1000
    f = np.abs(log["f_ext"] @ board.normal)
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    ax[0].plot(t, h, label="pad")
    ax[0].plot(t, h_d, "--", label="target")
    ax[0].set_ylabel("height above board (mm)")
    ax[0].set_ylim(-10, 130)
    ax[0].set_title(title)
    ax[1].plot(t, f, color="0.8", lw=0.5, label="raw")
    ax[1].plot(t, np.convolve(f, np.ones(20) / 20, mode="same"), label="20 ms avg")
    ax[1].plot(t, log["push"], "k--", label="asked")
    ax[1].set_ylabel("normal force (N)")
    ax[2].plot(t, np.linalg.norm(log["pos"] - log["target"], axis=1) * 1000, label="tracking error (mm)")
    ax[2].plot(t, log["tilt"], label="tilt (deg)")
    ax[3].plot(t, log["compute_us"], lw=0.5, label="controller compute (us)")
    ax[3].set_xlabel("time (s)")
    for x in ax:
        x.legend(fontsize=8, loc="upper right")
        x.grid(alpha=0.3)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    return out


if __name__ == "__main__":
    from board import Board
    path = Path(sys.argv[1])
    d = np.load(path, allow_pickle=True)
    log = {k: d[k] for k in ("t", "pos", "target", "push", "f_ext", "tilt", "compute_us")}
    board = Board(d["board_T"])
    print(plot(log, board, path.with_suffix(".png"), path.stem))
