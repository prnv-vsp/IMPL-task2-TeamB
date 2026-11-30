#!/usr/bin/env python3
"""The whole pipeline (run_all.py) on MuJoCo with a random setup, recorded as a video.

Random (--seed): the board's pose (shifted up to 3 cm, raised up to 1.5 cm, turned up to 6 deg, tilted up
to 2.5 deg; only the fake knows it), the SVG, its size and place on the board, and the duster: one pass
wipes the ink under the pressing pad with probability --erase-p (0.75), so a few passes may be needed.
The arm starts at the master view, shifted and turned with the board (the camera sees all 4 markers);
the hand is empty, the pen in its stand, the duster beside it. Nominal tool lengths are 5 mm off.

    cd calibration && source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
    python3 tests/sim_demo.py --seed 3 --out /tmp/demo          # -> /tmp/demo/pipeline.webm (+ all YAML/PNG)
Video: 3D scene, the wrist D435 live, the 6-axis force of the held tool's tip on the board, the step.
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CAL = HERE.parent
SIM = CAL.parent / 'impedance_sim'
MASTER = np.array([-0.3769, -0.2338, -0.2943, -1.6116, -0.0687, 1.3876, 1.68])   # sim_board.yaml master view


def rot(axis, deg):
    a = np.radians(deg)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def random_board(rng, out):
    """The sim board moved at random -> (board yaml path, 4x4 transform old -> new, description)."""
    sys.path.insert(0, str(SIM))
    from board import Board
    import config as C
    b = Board.load(C.SIM_BOARD_YAML)
    yaw, tx, ty = rng.uniform(-6, 6), rng.uniform(-2.5, 2.5), rng.uniform(-2.5, 2.5)
    d = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(0.0, 0.015)])
    c = np.mean(b.corners, axis=0)                                 # turn / tilt about the board's middle
    Rd = rot([0, 0, 1], yaw) @ rot([1, 0, 0], tx) @ rot([0, 1, 0], ty)
    D = np.eye(4)
    D[:3, :3], D[:3, 3] = Rd, c + d - Rd @ c
    T = D @ b.T
    corners = {i: [float(v) for v in D[:3, :3] @ p + D[:3, 3]] for i, p in enumerate(b.corners)}
    path = out / 'true_board.yaml'
    path.write_text(yaml.safe_dump({'T_base_drawing': T.tolist(), 'marker_centres_base': corners,
                                    'method': 'TRUE board for the fake (random; unknown to the scripts)'}))
    return path, D, (f'board moved ({d[0] * 1e3:+.0f}, {d[1] * 1e3:+.0f}, {d[2] * 1e3:+.0f}) mm, turned {yaw:+.1f} deg, '
                     f'tilted {tx:+.1f} / {ty:+.1f} deg')


def master_view(D):
    """The master view moved with the board: same camera pose relative to it (IK on the URDF model)."""
    import pinocchio as pin
    sys.path.insert(0, str(CAL))
    import calibration_sim as cal
    r = cal.Robot(pen_case='none')
    T0 = r.fk(MASTER)[1].homogeneous
    Tt = D @ T0
    q = MASTER.copy()
    for _ in range(500):
        pin.framesForwardKinematics(r.model, r.data, r.full_q(q))
        T = r.data.oMf[r.cam]
        e = np.r_[Tt[:3, 3] - T.translation, pin.log3(Tt[:3, :3] @ T.rotation.T)]
        if np.linalg.norm(e) < 1e-7:
            break
        J = pin.computeFrameJacobian(r.model, r.data, r.full_q(q), r.cam, pin.LOCAL_WORLD_ALIGNED)[:, r.arm_idx]
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e), r.lo, r.hi)
    if np.linalg.norm(e) > 1e-4:
        sys.exit('No master view for this board (IK); try another --seed')
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='/tmp/pipeline_demo', help='folder for the video and every file of the run')
    ap.add_argument('--erase-p', type=float, default=0.75, help='chance that one pass wipes the ink under the pad')
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--view', action='store_true', help='also the MuJoCo viewer (real time)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    board, D, what = random_board(rng, out)
    q = master_view(D)
    svgs = ['impl.svg', 'impl-heart.svg', 'robot-face.svg', 'circle-100mm.svg']
    svg = CAL.parent / 'erasebot' / 'svg' / svgs[rng.integers(len(svgs))]
    sys.path.insert(0, str(CAL))
    sys.path.insert(0, str(CAL.parent / 'erasebot'))
    from erasebot.drawing import load_svg
    aspect = load_svg(svg.read_bytes()).aspect
    W, H = 450.0, 300.0                                            # mm between the marker centres
    width = float(min(rng.uniform(120, 220), (H - 90) / aspect))
    x = float(rng.uniform(45, W - 45 - width))
    y = float(rng.uniform(45, H - 45 - width * aspect))
    print(f'seed {a.seed}: {what}\n  drawing {svg.name}, {width:.0f} mm wide at ({x:.0f}, {y:.0f}) mm from marker 3; '
          f'one erase pass wipes {a.erase_p:.0%} of the ink under the pad', flush=True)

    os.environ.update({'FAKE_FRANKA_TOOL': 'station', 'FAKE_FRANKA_BOARD': str(board),
                       'FAKE_FRANKA_Q': ','.join(f'{v:.5f}' for v in q), 'FAKE_FRANKA_ERASE_P': str(a.erase_p),
                       'FAKE_FRANKA_SEED': str(a.seed)})
    if not a.no_video:
        os.environ['FAKE_FRANKA_RECORD'] = str(out / 'pipeline.webm')
    if a.view:
        os.environ['FAKE_FRANKA_VIEW'] = '1'
    sys.path.insert(0, str(CAL / 'tests' / 'mujoco_fake'))
    (CAL / 'station_state.yaml').unlink(missing_ok=True)
    sys.argv = ['run_all.py', '--ip', 'fake', '--yes', '--out', str(out), '--svg', str(svg), '--width', f'{width:.1f}',
                '--x', f'{x:.1f}', '--y', f'{y:.1f}', '--pen-length', '0.155', '--pad-offset', '0.036',
                '--no-force-display']
    runpy.run_path(str(CAL / 'run_all.py'), run_name='__main__')
    import pylibfranka
    w = pylibfranka._base._get_world()
    print(f'\nTRUTH (sim): {int(w.ink.ink.sum())} ink pixels left on the board', flush=True)


if __name__ == '__main__':
    main()
