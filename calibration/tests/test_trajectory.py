"""trajectory.grid_strokes: every ink cell is wiped.

    python3 tests/test_trajectory.py          (in calibration/)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_grid_strokes_cover_every_ink_cell():
    """Random occupancy maps: every point of every ink (or unknown) cell is within the pad's
    radius of some stroke, i.e. wiped; clean maps give no strokes."""
    from trajectory import grid_strokes
    rng = np.random.default_rng(3)
    cell, track, top_left = 0.025, 0.030, (0.0, 0.3)

    def dist(p, a, b):
        ab = b - a
        t = 0.0 if not ab.any() else np.clip((p - a) @ ab / (ab @ ab), 0, 1)
        return np.linalg.norm(p - a - t * ab)
    for k in range(15):
        occ = (rng.random((12, 18)) < (0.05 + 0.02 * k)).astype(int)
        occ[rng.random(occ.shape) < 0.02] = -1
        strokes, sec, _ = grid_strokes(occ, cell, top_left, track=track)
        segs = [(s[i], s[i + 1]) for s in strokes for i in range(len(s) - 1)]
        for i, j in zip(*np.nonzero(occ)):
            u0, v1 = top_left[0] + j * cell, top_left[1] - i * cell
            for x in np.linspace(0, cell, 6):
                for y in np.linspace(0, cell, 6):
                    p = np.array([u0 + x, v1 - y])
                    assert min(dist(p, a, b) for a, b in segs) <= track / 2 + 1e-9, (k, i, j, x, y)
        assert sec > 0
    assert grid_strokes(np.zeros((4, 4)), cell, top_left, track=track)[0] == []


if __name__ == '__main__':
    test_grid_strokes_cover_every_ink_cell()
    print('PASS  test_grid_strokes_cover_every_ink_cell')
