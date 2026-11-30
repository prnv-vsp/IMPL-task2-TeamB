"""occ_map.build_map on the MuJoCo wrist camera vs. the ink actually drawn on the sim board.

    python3 tests/test_occ_map.py          (in calibration/; no ROS, no robot)
"""
import os
import sys
import types
from pathlib import Path

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / 'impedance_sim')]
import config as C                                     # noqa: E402
import occ_map as om                                   # noqa: E402
from board import Board                                # noqa: E402
from sim_camera import BoardInk                        # noqa: E402
from sim_robot import build_model, grip_width_for, init_data   # noqa: E402

A = types.SimpleNamespace(track=30.0, margin=2.5, px_per_mm=2.0, background_mm=15.0, contrast=40,
                          min_blob_mm2=2.0, min_ink_px=4)


def truth(ink, res):
    """Ink pixels per cell, from the sim's ink layer (exact)."""
    (ug, vt), c = res['grid_origin_uv'], res['cell_mm'] / 1000
    uv = ink.ink_uv()
    i, j = ((vt - uv[:, 1]) // c).astype(int), ((uv[:, 0] - ug) // c).astype(int)
    ok = (i >= 0) & (i < res['rows']) & (j >= 0) & (j < res['cols'])
    n = np.zeros((res['rows'], res['cols']), int)
    np.add.at(n, (i[ok], j[ok]), 1)
    return n


def run(tool, text):
    T, corners, uv, home = om.load_board(C.SIM_BOARD_YAML)
    b = Board.load(C.SIM_BOARD_YAML)
    m = build_model(b, tool)
    d = mujoco.MjData(m)
    init_data(m, d, home, grip_width_for(tool))
    ink = BoardInk(m, b)
    if text:
        ink.draw_text(text)
    ink.sync()
    cam = om.SimD435(types.SimpleNamespace(m=m, d=d))
    gray = cam.grey_frames(1)[0]
    L, r = om.TOOLS[tool]
    hidden = om.tool_mask(gray.shape, cam.K, cam.T_hand_cam, tool, L, r)
    cam.close()
    res, why = om.build_map(gray, uv, A, hidden, T)
    assert res is not None, why
    return res, truth(ink, res)


def test_impl_with_pen():
    res, n = run('pen', 'IMPL')
    occ = res['occupancy']
    assert (occ == -1).sum() == 0, 'the pen hides part of the board from the home pose'
    assert np.all(occ[n >= 20] == 1), 'a cell with ink was missed'      # clearly inked cells
    assert np.all(occ[n == 0] == 0), 'ink reported where there is none (pen, markers?)'
    assert ((occ == 1) == (n > 0)).mean() > 0.98


def test_clean_board():
    res, n = run('duster', '')
    assert n.sum() == 0 and (res['occupancy'] == 0).all(), res['occupancy']


def test_tool_hides_cells_from_straight_above():
    """From Yash's old master view the pen tip is over the board: those cells must be -1, not 0."""
    T, corners, uv, _ = om.load_board(C.SIM_BOARD_YAML)
    b = Board.load(C.SIM_BOARD_YAML)
    m = build_model(b, 'pen')
    d = mujoco.MjData(m)
    init_data(m, d, [-0.625, 0.172, -0.238, -1.413, 0.040, 1.580, -1.645], grip_width_for('pen'))
    BoardInk(m, b).sync()
    cam = om.SimD435(types.SimpleNamespace(m=m, d=d))
    gray = cam.grey_frames(1)[0]
    hidden = om.tool_mask(gray.shape, cam.K, cam.T_hand_cam, 'pen', *om.TOOLS['pen'])
    cam.close()
    res, _ = om.build_map(gray, uv, A, hidden, T)
    assert (res['occupancy'] == -1).sum() > 0 and (res['occupancy'] == 1).sum() == 0, res['occupancy']


if __name__ == '__main__':
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            pid = os.fork()                    # one OpenGL context per process
            if pid == 0:
                try:
                    fn()
                    print(f'PASS  {name}', flush=True)
                    os._exit(0)
                except Exception as e:         # noqa: BLE001
                    print(f'FAIL  {name}: {type(e).__name__}: {e}', flush=True)
                    os._exit(1)
            fails += os.waitpid(pid, 0)[1] != 0
    print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)
