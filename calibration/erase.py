#!/usr/bin/env python3
"""Erase the ink cells of an occupancy map with the duster, using the FR3's own controllers.

  plan  trajectory.py grid_strokes(): the fastest strokes over the occupied cells
        (rows or columns, gaps wiped through when that beats lifting, directions by DP)
  air   joint position control (FR3 internal joint impedance, min-jerk), as the calibration
        scripts: to --hover above each stroke start, and away again
  wipe  one Cartesian impedance motion per stroke (FR3 internal controller, --stiffness), driven
        by Cartesian velocity commands: we move a reference point, the robot's spring pulls the
        pad after it.
          down  reference along -normal (10 mm/s, the last 3 mm at --touch-speed) until the
                force reaches --force
          wipe  reference along the stroke (min-jerk segments at --wipe-speed). Along the normal
                it sits `depth` below the touched plane; an outer force loop trims the depth
                until the force is --force:   d(depth)/dt = --force-gain x (force - measured)
          up    reference back to 10 mm above the board; the motion ends at rest
        force = the FR3's estimate O_F_ext_hat_K along the normal, minus its in-air value
  then  to the board's master view (master_view_joints of the map's board file; else back to where it
        started); --rescan takes a new occupancy map there and prints what is left.

Inputs: duster_calibration.yaml (tcp_calibration_duster.py: the plane the pad face touches,
for the NOMINAL pad offset) and occ_map.yaml (occ_map.py, any board frame: it is mapped to the
base frame with its own board file and put onto the touched plane).

Real robot (Desk: Franka Hand, FCI on; duster grasped; hand on the stop; asks first):
  source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
  python3 erase.py --ip 172.16.0.2 --duster duster_calibration.yaml --map occ_map.yaml --force 10
MuJoCo (fake pylibfranka; FAKE_FRANKA_INK puts ink there, the pad wipes it above 2 N):
  PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH FAKE_FRANKA_INK=IMPL FAKE_FRANKA_Q=<home joints, comma> \\
      python3 erase.py --ip fake --yes --duster duster_calibration.yaml --map occ_map.yaml --rescan
"""
import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'impedance_sim'))       # config, board (after our own modules: trajectory.py)
import occ_map as om                                       # noqa: E402

UP_HEIGHT = 0.010          # m above the plane where a wipe motion ends
FAST_DOWN = 0.010          # m/s, reference speed down to 3 mm above the plane
SLOW_ZONE = 0.003          # m above the plane: from here on --touch-speed
TRACK_TAU = 0.02           # s, the reference follows its target with this time constant
ACC_MAX = 1.0              # m/s^2, on the commanded velocity (smooth for the FR3's motion checks)
FORCE_TAU = 0.02           # s, low-pass on the force


def min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def seg_time(length, speed, min_t=0.5):
    return max(1.875 * length / speed, min_t) if length > 0 else 0.0


# ----------------------------------------------------------------------------- inputs
def load_inputs(a):
    with open(a.map) as f:
        m = yaml.safe_load(f)
    board_file = a.map_board or m.get('board_file')
    if not board_file or not os.path.exists(board_file):
        sys.exit(f'Board file of the map not found ({board_file}); give --map-board')
    T_map = om.load_board(board_file)[0]
    with open(a.duster) as f:
        dc = yaml.safe_load(f)
    n = np.array(dc['plane_normal_form']['n'], float)
    d = float(dc['plane_normal_form']['d'])
    pad = a.pad_offset if a.pad_offset is not None else float(dc.get('pad_offset_nominal', 0.031))
    return m, board_file, T_map, n, d, pad


def grid_strokes(*args, **kw):
    """calibration/trajectory.py's planner, loaded by path: impedance_sim has a trajectory.py too, and
    whichever folder is first on sys.path would win a plain import."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('erase_trajectory', HERE / 'trajectory.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.grid_strokes(*args, **kw)


def strokes_on_plane(m, T_map, n, d, a):
    occ = np.array(m['occupancy'])
    strokes, est, axis = grid_strokes(occ, m['cell_mm'] / 1000, m['grid_top_left_uv'], track=m['track_mm'] / 1000,
                                      wipe_speed=a.wipe_speed, lift_time=a.lift_time)
    out = []
    for s in strokes:
        p = s @ T_map[:3, :2].T + T_map[:3, 3]                 # map's board frame -> base
        out.append(p - np.outer(p @ n + d, n))                 # onto the touched plane
    return out, est, axis, occ


# ----------------------------------------------------------------------------- air moves (position mode)
def air_to(arm, model, p_pad, n, a):
    """Joint move so the pad is at p_pad, pointing into the board. Via --clear above the board
    if the straight joint path would touch it (model check)."""
    q0 = arm.q()
    q1 = model.ik(p_pad, -n, q0)
    if q1 is None:
        sys.exit(f'No IK solution for the pad at {np.round(p_pad, 3).tolist()}')
    path = [q1]
    if not model.path_clear(q0, q1):
        T0 = model.tip_pose(q0)
        up0 = model.ik(T0.translation + n * a.clear, T0.rotation[:, 2], q0)
        up1 = model.ik(p_pad + n * a.clear, -n, q1)
        if up0 is None or up1 is None or not all(model.path_clear(x, y) for x, y in
                                                ((q0, up0), (up0, up1), (up1, q1))):
            sys.exit('No board-free way to the next stroke (model check)')
        path = [up0, up1, q1]
    for q in path:
        arm.move_joints(q, a.joint_speed)


# ----------------------------------------------------------------------------- one wipe (impedance mode)
def wipe(arm, strokes, n, d, pad_offset, a):
    """Strokes in ONE Cartesian impedance motion. strokes: a list of pad-centre polylines on the
    touched plane (base frame), or one polyline. Each: down until --force, follow it with the force
    loop, up to UP_HEIGHT; between strokes the reference travels at UP_HEIGHT to the next start
    (a pen lifting between letters). Returns a dict of what happened."""
    fr = arm.fr
    if isinstance(strokes, np.ndarray) and strokes.ndim == 2:
        strokes = [strokes]
    travel_speed = getattr(a, 'travel_speed', 0.08)

    def timed(pts, speed):
        segs, t_path = [], 0.0
        for p0, p1 in zip(pts[:-1], pts[1:]):
            T = seg_time(np.linalg.norm(p1 - p0), speed)
            segs.append((t_path, T, p0, p1))
            t_path += T
        return segs, t_path

    def at(segs, pts, tau):
        for t0, T, p0, p1 in segs:
            if tau <= t0 + T:
                return p0 + min_jerk(min(max((tau - t0) / T, 0.0), 1.0)) * (p1 - p0)
        return pts[-1]

    plans = [timed(np.asarray(s, float), a.wipe_speed) for s in strokes]
    st = {'phase': 'down', 'k': 0, 'ref': None, 'v': np.zeros(3), 'depth': 0.0, 'air': [], 'f': 0.0,
          't': 0.0, 't_w': None, 'why': None, 'F': [], 'D': [], 'H': [], 'done_strokes': 0}

    def step(state, t):
        dt = max(t - st['t'], 1e-4)
        st['t'] = t
        k = st['k']
        pts, (segs, t_path) = strokes[k], plans[k]
        # pad centre / pen tip from the joint angles with our model (arm.model was built with pad_offset). NOT from
        # O_T_EE: the robot's end-effector frame can be set elsewhere (the EraseBot UI's set_EE leaves it 90 mm
        # below the hand TCP on the lab robot)
        p = arm.model.tip_pose(np.array(state.q)).translation
        h = n @ p + d                                          # its height above the touched plane
        if st['ref'] is None:
            st['ref'], st['depth'] = p.copy(), -h
        f_raw = abs(np.array(state.O_F_ext_hat_K[:3]) @ n)
        if st['phase'] in ('down', 'travel') and -st['depth'] > 0.005:
            st['air'].append(f_raw)
        base = float(np.median(st['air'][-500:])) if st['air'] else 0.0
        st['f'] += min(dt / FORCE_TAU, 1.0) * ((f_raw - base) - st['f'])
        f = st['f']

        ph = st['phase']
        if ph not in ('up', 'stop', 'travel') and (f > a.max_force or h < -a.max_sink):
            st['why'] = (f'force {f:.1f} N > {a.max_force} N' if f > a.max_force
                         else f'{-h * 1e3:.0f} mm below the touched plane')
            st['phase'] = ph = 'up'
        if ph == 'down':
            st['depth'] += (FAST_DOWN if -st['depth'] > SLOW_ZONE else a.touch_speed) * dt
            if f >= a.force:
                st['phase'], st['t_w'] = 'wipe', t
            elif st['depth'] > a.max_depth:
                st['why'], st['phase'] = f'no {a.force} N within {a.max_depth * 1e3:.0f} mm of the plane', 'up'
            inplane = pts[0]
        elif ph == 'wipe':
            tau = t - st['t_w']
            rate = np.clip(a.force_gain * (a.force - f), -a.depth_rate, a.depth_rate)
            st['depth'] = float(np.clip(st['depth'] + rate * dt, -0.005, a.max_depth))
            inplane = at(segs, pts, tau)
            if tau > 0.5:
                st['F'].append(f)
                st['D'].append(st['depth'])
                st['H'].append(h)
            if tau >= t_path + 0.2:
                st['phase'] = 'up'
        elif ph == 'travel':
            tseg, ttot = st['travel']
            inplane = at(tseg, [strokes[k][0]], t - st['t_tr'])
            if t - st['t_tr'] >= ttot + 0.1:
                st['phase'] = 'down'
        else:
            inplane = at(segs, pts, t_path) if st['t_w'] is not None else pts[0]
        if st['phase'] == 'up':
            st['depth'] -= FAST_DOWN * dt
            if st['depth'] <= -UP_HEIGHT:
                st['depth'] = -UP_HEIGHT
                if st['t_w'] is not None:
                    st['done_strokes'] += 1
                if st['why'] is None and k + 1 < len(strokes):       # pen up: on to the next stroke
                    p_from = at(segs, pts, t_path) if st['t_w'] is not None else pts[0]
                    st['k'] = k = k + 1
                    st['travel'] = timed(np.array([p_from, strokes[k][0]]), travel_speed)
                    st['phase'], st['t_tr'], st['t_w'] = 'travel', t, None
                    inplane = p_from
                else:
                    st['phase'] = 'stop'

        target = inplane - n * st['depth']
        v_des = (target - st['ref']) / TRACK_TAU
        dv = v_des - st['v']
        lim = ACC_MAX * dt
        if np.linalg.norm(dv) > lim:
            dv *= lim / np.linalg.norm(dv)
        st['v'] = st['v'] + dv
        done = st['phase'] == 'stop' and np.linalg.norm(st['v']) < 2e-4 and np.linalg.norm(target - st['ref']) < 2e-4
        if done:
            st['v'] = np.zeros(3)
        st['ref'] = st['ref'] + st['v'] * dt
        cmd = fr.CartesianVelocities(list(st['v']) + [0.0, 0.0, 0.0])
        cmd.motion_finished = done
        return cmd

    arm._run(lambda: arm.robot.start_cartesian_velocity_control(fr.ControllerMode.CartesianImpedance), step)
    F, D = np.array(st['F']), np.array(st['D'])
    return {'why': st['why'], 'path_s': sum(tp for _, tp in plans), 'strokes_done': st['done_strokes'],
            'in_air_N': float(np.median(st['air'])) if st['air'] else 0.0,
            'force': (F.mean(), F.min(), F.max(), *np.percentile(F, [5, 95])) if F.size else None,
            'depth_mm': (D.min() * 1e3, D.max() * 1e3) if D.size else None}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--duster', default=str(HERE / 'duster_calibration.yaml'), help='tcp_calibration_duster.py output')
    ap.add_argument('--map', default=str(HERE / 'occ_map.yaml'), help='occ_map.py output')
    ap.add_argument('--map-board', help="board file the map was made with (default: the map's board_file)")
    ap.add_argument('--pad-offset', type=float, help='hand TCP -> pad face [m] (default: the duster calibration\'s nominal)')
    ap.add_argument('--force', type=float, default=10.0, help='rubbing force [N]')
    ap.add_argument('--stiffness', type=float, default=1000.0, help='FR3 Cartesian impedance along the hand z (into the board) [N/m]')
    ap.add_argument('--lat-stiffness', type=float, default=3000.0,
                    help='FR3 Cartesian impedance along the hand x, y (along the board) [N/m]: the pad lags its '
                         'reference by friction / this (0.3 x 10 N / 1000 N/m = 3 mm cuts the corners)')
    ap.add_argument('--rot-stiffness', type=float, default=150.0, help='FR3 Cartesian impedance, rotation [Nm/rad]')
    ap.add_argument('--wipe-speed', type=float, default=0.05, help='pad speed while wiping [m/s]')
    ap.add_argument('--touch-speed', type=float, default=0.003, help='reference speed for the last 3 mm and the press [m/s]')
    ap.add_argument('--force-gain', type=float, default=0.002, help='outer loop: depth rate per N of force error [m/s/N]')
    ap.add_argument('--depth-rate', type=float, default=0.01, help='outer loop: max depth rate [m/s]')
    ap.add_argument('--max-depth', type=float, default=0.03, help='reference never deeper than this below the plane [m]')
    ap.add_argument('--max-force', type=float, default=25.0, help='lift if the force goes above this [N]')
    ap.add_argument('--max-sink', type=float, default=0.015, help='lift if the pad is this far below the plane [m]')
    ap.add_argument('--hover', type=float, default=0.03, help='pad height above the board for the air moves [m]')
    ap.add_argument('--clear', type=float, default=0.15, help='detour height if a straight air move would touch [m]')
    ap.add_argument('--joint-speed', type=float, default=0.2, help='fastest joint in the air moves [rad/s]')
    ap.add_argument('--lift-time', type=float, default=10.0, help='planner: cost of one lift + touchdown [s]')
    ap.add_argument('--rescan', action='store_true', help='at the end: back home, new occupancy map, print it')
    ap.add_argument('--rescan-out', default=str(HERE / 'occ_map_after'), help='rescan map, without extension')
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: do not ask before moving')
    ap.add_argument('--ip', default='172.16.0.2')
    a = ap.parse_args()
    if a.yes and a.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')
    if not 0 < a.force < a.max_force <= 30:
        sys.exit('need 0 < --force < --max-force <= 30 N')
    a.reflex_force = a.max_force                      # libfranka: contact above this, reflex above +5 N
    a.lift = a.clear

    m, board_file, T_map, n, d, pad = load_inputs(a)
    strokes, est, axis, occ = strokes_on_plane(m, T_map, n, d, a)
    n_cells = int((occ != 0).sum())
    if not strokes:
        print('The map has no ink cells: nothing to erase.')
        return
    print(f'{n_cells} cells to erase ({int((occ == -1).sum())} unknown, wiped to be safe): '
          f'{len(strokes)} stroke(s) along the {axis}, about {est:.0f} s.')
    for k, s in enumerate(strokes):
        print(f'  stroke {k + 1}: {len(s)} points, {np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1)) * 1e3:.0f} mm')
    print(f'Force {a.force:.1f} N (outer loop), Cartesian stiffness {a.stiffness:.0f} N/m into the board, '
          f'{a.lat_stiffness:.0f} N/m along it, '
          f'wipe {a.wipe_speed * 1e3:.0f} mm/s, pad {pad * 1e3:.1f} mm below the hand TCP.')

    import tcp_calibration as tc
    model = tc.Model(pad, a.camera_side)              # robot + pad along TCP z, for IK and collision checks
    arm = tc.FrankaArm(a, model)
    # libfranka: stiffness per axis of the stiffness frame K (= the end effector, Desk's Franka Hand TCP,
    # z into the board): soft along z for the force loop, stiff along x, y so friction can't drag the pad.
    arm.robot.set_cartesian_impedance([a.lat_stiffness] * 2 + [a.stiffness] + [a.rot_stiffness] * 3)
    q_home = om.load_board(board_file)[3]                # the master view (camera sees the board), for the rescan
    if q_home is None:
        q_home = arm.q()                                  # no master view saved: back to where it started
    if not a.yes and input('Duster held, area clear, hand on the stop. Start? The arm will move. [y/N] '
                           ).strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')

    t0, results = time.time(), []
    for k, s in enumerate(strokes):
        air_to(arm, model, s[0] + n * a.hover, n, a)
        r = wipe(arm, s, n, d, pad, a)
        results.append(r)
        f = r['force']
        print(f'  stroke {k + 1}: ' + (f'force {f[0]:.1f} N (90 % of the time {f[3]:.1f}..{f[4]:.1f}, '
                                       f'all {f[1]:.1f}..{f[2]:.1f}), '
                                       f'depth {r["depth_mm"][0]:.1f}..{r["depth_mm"][1]:.1f} mm' if f else 'no wipe')
              + f', in-air force {r["in_air_N"]:.2f} N' + (f'  STOPPED: {r["why"]}' if r['why'] else ''))
        if r['why']:
            break
    arm.move_joints(model.ik(model.tip_pose(arm.q()).translation + n * a.hover, -n, arm.q()), a.joint_speed)
    a.yes = True                                      # already confirmed
    om.go_home(arm, model, q_home, n, a)
    print(f'Erasing took {time.time() - t0:.0f} s (wall clock).')

    if a.rescan:
        s_ = m.get('settings', {})
        ma = types.SimpleNamespace(track=m['track_mm'], margin=m['margin_mm'], px_per_mm=s_.get('px_per_mm', 2.0),
                                   background_mm=s_.get('background_mm', 15.0), contrast=s_.get('contrast', 40),
                                   min_blob_mm2=s_.get('min_blob_mm2', 2.0), min_ink_px=s_.get('min_ink_px', 4))
        T_b, _, uv, _ = om.load_board(board_file)
        cam = om.SimD435(arm.robot.w) if a.ip == 'fake' else om.RealSense(model)
        try:
            gray = np.median(np.stack(cam.grey_frames(10)), axis=0).astype(np.uint8)
            hidden = om.tool_mask(gray.shape, cam.K, cam.T_hand_cam, 'duster', pad, om.TOOLS['duster'][1])
        finally:
            cam.close()
        res, why = om.build_map(gray, uv, ma, hidden, T_b)
        if res is None:
            sys.exit(f'Rescan failed: {why}')
        o = res['occupancy']
        import cv2
        cv2.imwrite(a.rescan_out + '.png', om.draw_map(res))
        with open(a.rescan_out + '.yaml', 'w') as f:
            yaml.safe_dump({'occupancy': o.tolist(), 'cell_mm': float(res['cell_mm']), 'track_mm': ma.track,
                            'margin_mm': ma.margin, 'grid_top_left_uv': [float(v) for v in res['grid_origin_uv']],
                            'board_file': os.path.abspath(board_file), 'settings': s_}, f, sort_keys=False)
        print(f'\nSaved {a.rescan_out}.yaml / .png (erase.py --map {a.rescan_out}.yaml wipes what is left)')
        print('After erasing (marker 3 top-left):')
        for row in o:
            print('  ' + ' '.join({1: '#', 0: '.', -1: '?'}[v] for v in row))
        print(f'{int((o == 1).sum())} cells still with ink, {int((o == -1).sum())} unknown')


if __name__ == '__main__':
    main()
