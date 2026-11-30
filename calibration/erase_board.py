#!/usr/bin/env python3
"""Erase the board in one go: picture from the home pose -> occupancy map -> erase plan -> wipe at >= 10 N.

  1 home     joint move to the board's master view (master_view_joints of --board), duster in the gripper
  2 picture  --frames D435 images, median per pixel (occ_map.py)
  3 map      ink cells of the board, 30 mm duster track (occ_map.build_map) -> OUT/occ_map_pass<k>.yaml/.png
  4 plan     the fastest strokes over the ink cells (trajectory.grid_strokes) -> OUT/erase_plan_pass<k>.png
  5 erase    for every stroke, joint moves to --offset (10 mm) above its start, then ONE Cartesian velocity
             session (Cartesian impedance underneath), the method of test_duster_force.py:
               settle   0.3 s still: the in-air force
               approach down at <= --approach-speed; the force law takes over near the board
               press    v_down = --gain x (target - F), rate-limited; until the force is within 1 N for 0.5 s
               wipe     the pad follows the stroke: min-jerk feed-forward + feedback on where the PAD really is
                        (--track-gain), so friction cannot hold it back; the force law keeps running
               lift     up at 5 mm/s to --offset above the board
             target force = --min-force (10 N) + --force-margin (2 N): the lab test at a 10 N target swung
             9.4..12.9 N while sliding, so aiming 2 N higher keeps it at or above 10 N.
             Pad position from the joint angles with our model (not O_T_EE: the robot's end-effector frame
             was ~81 mm off in the lab when the EraseBot UI had set it).
  6 again    back home, new picture and map; erase what is left, up to --passes times, then report.

Safety: asks before moving (real robot). Force above target + --over (8 N) or the pad more than --max-sink below
the duster plane -> brake and lift, the script stops. No contact --below (10 mm) past the plane -> stops.
libfranka's reflex at --reflex-force (25 N; it stops the robot at +5 N). Hand on the external stop.

Inputs: --board  camera board calibration with master_view_joints (EraseBot UI: Board -> Calibrate with the camera)
        --duster tcp_calibration_duster.py output: the plane the pad face touches and the pad offset it used

Real robot (Desk: FCI on; duster grasped; asks first):
  source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
  python3 erase_board.py --ip 172.16.0.2 --board ../erasebot/config/board_calibration.local.yaml \\
      --duster duster_calibration.yaml
  python3 erase_board.py ... --plan-only        # home, picture, map and plan only; the duster never touches
  python3 erase_board.py ... --check-markers    # hover 50 mm above each calibrated marker: is the calibration right?
MuJoCo (fake pylibfranka; FAKE_FRANKA_INK puts ink on the board, its duster is truly 31 mm):
  PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH FAKE_FRANKA_INK=IMPL \\
      python3 erase_board.py --ip fake --yes --board <sim board yaml> --duster <sim duster yaml>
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
sys.path.append(str(HERE.parent / 'impedance_sim'))
import erase as er                                       # noqa: E402
import occ_map as om                                     # noqa: E402

A_NORMAL = 0.05          # m/s^2: commanded acceleration limit along the normal (test_duster_force)
A_PLANE = 0.10           # m/s^2: in the plane
T_LP = 0.02              # s: force low-pass
SETTLE = 0.3             # s: in-air force at the start of every session


def default_duster():
    for p in (HERE / 'duster_calibration.yaml', HERE / 'results' / 'duster_2026-11-30' / 'duster_calibration.yaml'):
        if p.exists():
            return str(p)
    return str(HERE / 'duster_calibration.yaml')


# ----------------------------------------------------------------------------- picture -> map -> plan
def take_map(arm, model, a, board, pad, k):
    """Home, picture, occupancy map (saved). -> (map dict as erase.py reads it, occupancy)."""
    T, corners, uv, home = om.load_board(board)
    om.go_home(arm, model, home, T[:3, 2], types.SimpleNamespace(lift=0.08, joint_speed=a.joint_speed, yes=True))
    cam = om.SimD435(arm.robot.w) if a.ip == 'fake' else om.RealSense(model)
    try:
        gray = np.median(np.stack(cam.grey_frames(a.frames)), axis=0).astype(np.uint8)
        hidden = om.tool_mask(gray.shape, cam.K, cam.T_hand_cam, 'duster', pad, om.TOOLS['duster'][1])
    finally:
        cam.close()
    ma = types.SimpleNamespace(track=a.track, margin=a.margin, contrast=a.contrast, background_mm=a.background_mm,
                               min_ink_px=a.min_ink_px, min_blob_mm2=a.min_blob_mm2, px_per_mm=a.px_per_mm,
                               tool='duster', board=board, out=str(Path(a.out) / f'occ_map_pass{k}'))
    res, why = om.build_map(gray, uv, ma, hidden, T)
    if res is None:
        import cv2
        cv2.imwrite(ma.out + '_camera.png', gray)
        sys.exit(f'No map: {why}. Saved the grey image as {ma.out}_camera.png; check the home pose.')
    om.save(res, ma, T, gray)
    occ = res['occupancy']
    print(f'Map (pass {k}): {res["rows"]} x {res["cols"]} cells of {res["cell_mm"]:.1f} mm, marker 3 top-left:')
    for row in occ:
        print('  ' + ' '.join({1: '#', 0: '.', -1: '?'}[v] for v in row))
    print(f'{int((occ == 1).sum())} cells with ink, {int((occ == -1).sum())} unknown')
    return yaml.safe_load(Path(ma.out + '.yaml').read_text()), occ


def save_plan_png(m, strokes_uv, path):
    import cv2
    occ, cell = np.array(m['occupancy']), m['cell_mm'] / 1000
    px, (ul, vt), (R, Cn) = 4.0, m['grid_top_left_uv'], occ.shape
    img = np.full((round(R * cell * 1000 * px), round(Cn * cell * 1000 * px), 3), 255, np.uint8)
    to_px = lambda u, v: (int(round((u - ul) * 1000 * px)), int(round((vt - v) * 1000 * px)))   # noqa: E731
    for i, j in zip(*np.nonzero(occ)):
        cv2.rectangle(img, to_px(ul + j * cell, vt - i * cell), to_px(ul + (j + 1) * cell, vt - (i + 1) * cell),
                      (150, 220, 150) if occ[i, j] == 1 else (180, 180, 180), -1)
    for s in strokes_uv:
        pts = np.array([to_px(u, v) for u, v in s], np.int32)
        cv2.polylines(img, [pts], False, (200, 60, 30), 3)
        cv2.circle(img, tuple(int(v) for v in pts[0]), 8, (30, 30, 200), -1)
    cv2.imwrite(path, img)


# ----------------------------------------------------------------------------- one stroke, force-controlled
def smooth_path(pts, radius, speed, ramp):
    """The stroke as a path the pad never stops on: corners rounded (radius, at most 45 % of the shorter
    neighbouring segment), constant speed, a smooth speed-up / slow-down of `ramp` s at the two ends only.
    A pad that stops on the board sticks (static friction) and then jumps free: the force collapses.
    -> (path points every ~0.5 mm, duration s, table of (arc length, speed) every 1 ms)."""
    out = [pts[0]]
    for k in range(1, len(pts) - 1):
        a_, b_, c_ = pts[k - 1], pts[k], pts[k + 1]
        r = min(radius, 0.45 * np.linalg.norm(b_ - a_), 0.45 * np.linalg.norm(c_ - b_))
        p0 = b_ + (a_ - b_) / np.linalg.norm(a_ - b_) * r
        p2 = b_ + (c_ - b_) / np.linalg.norm(c_ - b_) * r
        for u in np.linspace(0, 1, 12):                    # quadratic Bezier round the corner
            out.append((1 - u)**2 * p0 + 2 * u * (1 - u) * b_ + u**2 * p2)
    out.append(pts[-1])
    dense = [out[0]]
    for p, q in zip(out[:-1], out[1:]):
        m = max(1, int(np.ceil(np.linalg.norm(q - p) / 0.0005)))
        dense += [p + (q - p) * j / m for j in range(1, m + 1)]
    path = np.array(dense)
    L = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    ramp = min(ramp, L / speed)                            # short stroke: shorter ramps
    T = L / speed + ramp                                   # each ramp covers half its time at full speed
    tt = np.arange(0.0, T + 1e-3, 1e-3)
    up = np.clip(tt / ramp, 0, 1)
    down = np.clip((T - tt) / ramp, 0, 1)
    v = speed * np.minimum(er.min_jerk(up), er.min_jerk(down))
    s = np.minimum(np.cumsum(v) * 1e-3, L)
    return path, T, np.c_[s, v]


def wipe_stroke(arm, model, pts, n, d, target, a):
    """One Cartesian velocity session over the polyline pts (pad centre on the duster plane, base frame).
    -> dict(why, force samples while wiping, pad lag)."""
    path, t_path, s_of_t = smooth_path(np.asarray(pts, float), a.corner_radius, a.wipe_speed, a.ramp_time)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

    def ref(tau):                                          # desired pad position and velocity on the stroke
        i = min(int(tau * 1000), len(s_of_t) - 1)
        s, v = s_of_t[i]
        k = min(int(np.searchsorted(arc, s)), len(path) - 1)
        k0 = max(k - 1, 0)
        seg = path[k] - path[k0]
        L = np.linalg.norm(seg)
        if L < 1e-9:
            return path[k], np.zeros(3)
        return path[k0] + (s - arc[k0]) / L * seg, v * seg / L

    v_max = 1.5 * a.wipe_speed + 0.01
    st = dict(phase='settle', t_ph=0.0, base=[], b=None, f=None, ok=None, vn=0.0, vt=np.zeros(3), contact=False,
              why=None, F=[], E=[], t_prev=None, rec=[])

    def step(state, t):
        dt = 0.0 if st['t_prev'] is None else min(max(t - st['t_prev'], 0.0), 0.005)
        st['t_prev'] = t
        p = model.tip_pose(np.array(state.q)).translation           # pad face from the joint angles
        h = float(n @ p + d)                                          # its height above the duster plane
        raw = abs(float(np.array(state.O_F_ext_hat_K[:3]) @ n))
        st['f'] = raw if st['f'] is None else st['f'] + dt / T_LP * (raw - st['f'])
        ph = st['phase']
        if ph == 'settle':
            st['base'].append(raw)
            if t >= SETTLE:
                st['b'], st['phase'], st['t_ph'] = float(np.median(st['base'])), 'approach', t
        F = st['f'] - (st['b'] or 0.0)
        if st['b'] is not None and F > 1.0:
            st['contact'] = True
        ph = st['phase']
        if ph not in ('lift', 'stop') and st['why'] is None:
            if F > target + a.over:
                st['why'] = f'force {F:.1f} N above {target + a.over:.0f} N'
            elif h < -a.max_sink:
                st['why'] = f'pad {-h * 1e3:.0f} mm below the duster plane'
            elif not st['contact'] and h < -a.below:
                st['why'] = f'no contact {a.below * 1e3:.0f} mm below the duster plane (plane or pad offset wrong?)'
            elif t - st['t_ph'] > (t_path + 15.0 if ph == 'wipe' else 30.0):
                st['why'] = f'timeout in {ph}'
            if st['why'] is not None:
                st['phase'], st['t_ph'] = 'lift', t
                ph = 'lift'

        # along the normal (positive = down)
        if ph == 'settle':
            vn_t = 0.0
        elif ph in ('approach', 'press', 'wipe'):
            vn_t = float(np.clip(a.gain * (target - F), -a.normal_speed, a.normal_speed))
            if not st['contact']:
                vn_t = min(vn_t, a.approach_speed)
        elif ph == 'lift':
            vn_t = -0.005
            if h > a.offset:
                st['phase'], st['t_ph'] = 'stop', t
        else:
            vn_t = 0.0
        st['vn'] += float(np.clip(vn_t - st['vn'], -A_NORMAL * dt, A_NORMAL * dt))

        # in the plane
        vt_t = np.zeros(3)
        if ph in ('approach', 'press'):
            if st['contact']:
                st['phase'] = 'press'
            steady = st['contact'] and abs(F - target) < 1.0
            st['ok'] = (st['ok'] or t) if steady else None
            if st['ok'] is not None and t - st['ok'] >= 0.5:
                st['phase'], st['t_ph'] = 'wipe', t
        elif ph == 'wipe':
            tau = t - st['t_ph']
            p_des, v_ff = ref(tau)
            e = p_des - p
            e -= n * (n @ e)                                          # in-plane error: friction lag, drift
            vt_t = v_ff + a.track_gain * e
            sp = np.linalg.norm(vt_t)
            if sp > v_max:
                vt_t *= v_max / sp
            if tau > 0.3:
                st['F'].append(F)
                st['E'].append(float(np.linalg.norm(e)))
            if tau >= t_path and np.linalg.norm(e) < 0.0005 or tau > t_path + 5.0:
                st['phase'], st['t_ph'] = 'lift', t
        dv = vt_t - st['vt']
        lim = A_PLANE * dt
        if np.linalg.norm(dv) > lim:
            dv *= lim / np.linalg.norm(dv)
        st['vt'] = st['vt'] + dv
        st['vt'] -= n * (n @ st['vt'])

        st['rec'].append((t, ph, F, h, *p, st['vn'], *st['vt']))
        cmd = arm.fr.CartesianVelocities(list(-n * st['vn'] + st['vt']) + [0.0, 0.0, 0.0])
        cmd.motion_finished = st['phase'] == 'stop' and abs(st['vn']) < 1e-9 and np.linalg.norm(st['vt']) < 1e-9
        if st['phase'] == 'stop':                                     # ramp the rest down, then finish
            st['vn'] = float(np.sign(st['vn']) * max(abs(st['vn']) - A_NORMAL * dt, 0.0))
            sp = np.linalg.norm(st['vt'])
            st['vt'] = st['vt'] * (max(sp - A_PLANE * dt, 0.0) / sp) if sp > 0 else st['vt']
        return cmd

    # stiffness per axis of the end-effector frame (z = into the board): --stiffness sets how fast the force
    # law builds force (time constant 1 / (stiffness x gain)); stiff along the board so friction drags the pad less
    arm.robot.set_cartesian_impedance([a.lat_stiffness] * 2 + [a.stiffness] + [a.rot_stiffness] * 3)
    try:
        arm._run(lambda: arm.robot.start_cartesian_velocity_control(arm.fr.ControllerMode.CartesianImpedance), step)
    finally:
        try:                                   # after Ctrl-C the robot may still be in "Move": then it refuses
            arm.robot.set_cartesian_impedance([1000.0] * 3 + [150.0] * 3)
        except Exception:
            pass
    return {'why': st['why'], 'F': np.array(st['F']), 'E': np.array(st['E']), 'path_s': t_path, 'rec': st['rec']}


def drop_single_cells(occ):
    """Ink cells with no ink in any of their 8 neighbours -> clean (specks, glare, a marker edge). -> (occ, how many)."""
    ink = occ == 1
    pad = np.pad(ink, 1)
    nb = sum(np.roll(np.roll(pad, di, 0), dj, 1) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj)[1:-1, 1:-1]
    single = ink & (nb == 0)
    out = occ.copy()
    out[single] = 0
    return out, [(int(i), int(j)) for i, j in zip(*np.nonzero(single))]


# ----------------------------------------------------------------------------- calibration check
def check_markers(arm, model, a, n, d):
    """Hover the duster above each marker centre of the board file. If it is not above the real marker, the
    board calibration is wrong: everything this script wipes lands off by the same error."""
    import calibration_sim as cal
    _, corners, _, home = om.load_board(a.board)
    print(f'Hovering the duster {a.check_height * 1e3:.0f} mm above each marker centre of {a.board}.')
    for i, c in zip(cal.MARKER_IDS, corners):
        p = c - n * (n @ c + d)                       # onto the duster plane
        if model.ik(p + n * a.check_height, -n, arm.q()) is None:
            print(f'Marker {i}: out of reach with the duster pointing straight down, skipped.')
            continue
        er.air_to(arm, model, p + n * a.check_height, n, a)
        msg = f'Marker {i}: the duster should be {a.check_height * 1e3:.0f} mm right above its centre.'
        if a.yes:
            print(msg)
        elif input(msg + ' Note how far off it is (mm, which way). Enter = next, q = stop ').strip().lower() == 'q':
            break
    er.air_to(arm, model, model.tip_pose(arm.q()).translation + n * 0.10, n, a)
    print('Done. If the duster was off, recalibrate the board (EraseBot UI: Board -> Calibrate with the camera).')


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--board', default=str(HERE.parent / 'erasebot' / 'config' / 'board_calibration.local.yaml'),
                    help='camera board calibration with master_view_joints (the home pose)')
    ap.add_argument('--duster', default=default_duster(), help='tcp_calibration_duster.py output')
    ap.add_argument('--pad-offset', type=float, help='hand TCP -> pad face [m] (default: the duster calibration\'s)')
    ap.add_argument('--out', default=str(HERE / 'erase_run'), help='folder for the maps and plans')
    ap.add_argument('--passes', type=int, default=3, help='erase, look again, erase what is left: up to this often')
    ap.add_argument('--check-markers', action='store_true',
                    help='only hover the duster --check-height above each marker centre of --board, one by one: '
                         'shows where the calibration thinks the markers are; nothing is touched')
    ap.add_argument('--check-height', type=float, default=0.05, help='[m] above the board for --check-markers')
    ap.add_argument('--keep-single', action='store_true',
                    help='also wipe single ink cells with no ink around them (default: ignored as specks)')
    ap.add_argument('--plan-only', action='store_true', help='home, picture, map and plan; no erasing')
    # force
    ap.add_argument('--min-force', type=float, default=10.0, help='the force should not drop below this [N]')
    ap.add_argument('--force-margin', type=float, default=2.0, help='target = --min-force + this [N]')
    ap.add_argument('--gain', type=float, default=0.001,
                    help='force law: m/s per N of force error (time constant 1 / (stiffness x gain) = 0.5 s)')
    ap.add_argument('--stiffness', type=float, default=2000.0,
                    help='Cartesian impedance into the board [N/m]; with --gain it sets how fast the force law reacts')
    ap.add_argument('--lat-stiffness', type=float, default=3000.0, help='Cartesian impedance along the board [N/m]')
    ap.add_argument('--rot-stiffness', type=float, default=150.0, help='[Nm/rad]')
    ap.add_argument('--normal-speed', type=float, default=0.01, help='force law: fastest up / down [m/s]')
    ap.add_argument('--over', type=float, default=8.0, help='lift and stop above target + this [N]')
    ap.add_argument('--reflex-force', type=float, default=25.0, help='libfranka reflex: contact above this, stop +5 N')
    # motion
    ap.add_argument('--wipe-speed', type=float, default=0.02, help='pad speed along the strokes [m/s]')
    ap.add_argument('--corner-radius', type=float, default=0.012, help='stroke corners rounded to this [m]')
    ap.add_argument('--ramp-time', type=float, default=1.0, help='speed-up / slow-down at the stroke ends [s]')
    ap.add_argument('--track-gain', type=float, default=2.0,
                    help='[1/s] feedback on the pad\'s real position along the stroke (friction holds it back)')
    ap.add_argument('--offset', type=float, default=0.010, help='each touchdown starts this far above the plane [m]')
    ap.add_argument('--hover', type=float, default=0.03, help='air moves this far above the plane [m]')
    ap.add_argument('--approach-speed', type=float, default=0.002, help='down until contact [m/s]')
    ap.add_argument('--below', type=float, default=0.010, help='stop if no contact this far past the plane [m]')
    ap.add_argument('--max-sink', type=float, default=0.015, help='stop if the pad is this far below the plane [m]')
    ap.add_argument('--clear', type=float, default=0.15, help='detour height if a straight air move would touch [m]')
    ap.add_argument('--joint-speed', type=float, default=0.2)
    ap.add_argument('--lift-time', type=float, default=10.0, help='planner: cost of one lift + touchdown [s]')
    # map (occ_map.py)
    ap.add_argument('--track', type=float, default=30.0, help='duster track width [mm]')
    ap.add_argument('--margin', type=float, default=2.5, help='per side [mm]: cell = track - 2 x margin')
    ap.add_argument('--contrast', type=int, default=40)
    ap.add_argument('--background-mm', type=float, default=15.0)
    ap.add_argument('--min-ink-px', type=int, default=4)
    ap.add_argument('--min-blob-mm2', type=float, default=2.0)
    ap.add_argument('--px-per-mm', type=float, default=2.0)
    ap.add_argument('--frames', type=int, default=10)
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: do not ask before moving')
    ap.add_argument('--ip', default='172.16.0.2')
    a = ap.parse_args()
    if a.yes and a.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')
    target = a.min_force + a.force_margin
    if not 2.0 <= a.min_force <= 15.0 or not target + a.over <= a.reflex_force <= 30.0:
        sys.exit('need --min-force 2..15 N and target + --over <= --reflex-force <= 30 N')
    for f, what in ((a.board, '--board'), (a.duster, '--duster')):
        if not os.path.exists(f):
            sys.exit(f'{what}: {f} not found')
    Path(a.out).mkdir(parents=True, exist_ok=True)

    dc = yaml.safe_load(Path(a.duster).read_text())
    n, d = np.array(dc['plane_normal_form']['n'], float), float(dc['plane_normal_form']['d'])
    pad = a.pad_offset if a.pad_offset is not None else float(dc.get('pad_offset_nominal', 0.031))
    if om.load_board(a.board)[3] is None:
        sys.exit(f'{a.board} has no master_view_joints: calibrate the board with the camera first')
    print(f'Board {a.board}\nDuster {a.duster}: pad offset {pad * 1e3:.1f} mm, plane n {np.round(n, 4).tolist()} '
          f'd {d:+.4f}\nForce: target {target:.0f} N (never below {a.min_force:.0f} N wanted), stop above '
          f'{target + a.over:.0f} N, robot reflex {a.reflex_force:.0f} N. Wipe {a.wipe_speed * 1e3:.0f} mm/s.')

    import tcp_calibration as tc
    model = tc.Model(pad, a.camera_side)
    arm = tc.FrankaArm(a, model)
    a.lift = a.clear
    if not a.yes and input('Duster in the gripper, area clear, hand on the stop. Go to the home pose and take a '
                           'picture? The arm will move. [y/N] ').strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')

    if a.check_markers:
        check_markers(arm, model, a, n, d)
        return
    t0, history = time.time(), []
    for k in range(1, a.passes + 2):
        m, occ = take_map(arm, model, a, a.board, pad, k)
        if not a.keep_single:
            occ, dropped = drop_single_cells(occ)
            m['occupancy'] = occ.tolist()
            if dropped:
                print(f'Ignored {len(dropped)} single ink cell(s) with no ink around them (row, col): {dropped}')
        T_map = om.load_board(a.board)[0]
        history.append(int((occ == 1).sum()))
        if history[-1] == 0:
            print('The board is clean.')
            break
        if k > a.passes:
            print(f'{history[-1]} cells still have ink after {a.passes} pass(es).')
            break
        strokes, est, axis, _ = er.strokes_on_plane(m, T_map, n, d, a)
        strokes_uv = [(s - T_map[:3, 3]) @ T_map[:3, :2] for s in strokes]
        save_plan_png(m, strokes_uv, str(Path(a.out) / f'erase_plan_pass{k}.png'))
        print(f'Plan (pass {k}): {len(strokes)} stroke(s) along the {axis}, '
              f'{sum(np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in strokes) * 1e3:.0f} mm; '
              f'saved erase_plan_pass{k}.png')
        if a.plan_only:
            print('--plan-only: not erasing.')
            break
        if k == 1 and not a.yes and input(f'Erase {len(strokes)} stroke(s) at {target:.0f} N? The duster will touch '
                                          'the board. [y/N] ').strip().lower() != 'y':
            sys.exit('aborted before erasing')
        for j, s in enumerate(strokes, 1):
            er.air_to(arm, model, s[0] + n * a.hover, n, a)
            q = model.ik(s[0] + n * a.offset, -n, arm.q())
            if q is None:
                sys.exit(f'stroke {j}: no IK {a.offset * 1e3:.0f} mm above its start')
            if k == 1 and j == 1 and not a.yes:
                if input(f'The duster is {a.hover * 1e3:.0f} mm above the start of the first stroke. Is it above the '
                         'INK (check the map)? Only then it goes down. [y/N] ').strip().lower() != 'y':
                    arm.move_joints(model.ik(s[0] + n * a.clear, -n, arm.q()), a.joint_speed / 2)
                    sys.exit('Not above the ink: the board calibration does not match the board. Run '
                             '--check-markers to see where it puts the markers, and recalibrate.')
            arm.move_joints(q, a.joint_speed / 3)
            r = wipe_stroke(arm, model, s, n, d, target, a)
            rec = r['rec']
            np.savez(Path(a.out) / f'samples_pass{k}_stroke{j}.npz', t=[x[0] for x in rec], phase=[x[1] for x in rec],
                     F=[x[2] for x in rec], h=[x[3] for x in rec], p=[x[4:7] for x in rec], vn=[x[7] for x in rec],
                     vt=[x[8:11] for x in rec], stroke=s, n=n, d=d, target=target)
            F, E = r['F'], r['E']
            if F.size:
                print(f'  stroke {j}/{len(strokes)}: force mean {F.mean():.1f} N, min {F.min():.1f}, max {F.max():.1f} '
                      f'({np.mean(F < a.min_force) * 100:.0f} % of the time below {a.min_force:.0f} N); '
                      f'pad behind the stroke by {np.median(E) * 1e3:.1f} mm typical, {E.max() * 1e3:.1f} mm max'
                      + (f'  STOPPED: {r["why"]}' if r['why'] else ''))
            else:
                print(f'  stroke {j}/{len(strokes)}: no wipe' + (f'  STOPPED: {r["why"]}' if r['why'] else ''))
            if r['why']:
                arm.move_joints(model.ik(model.tip_pose(arm.q()).translation + n * a.hover, -n, arm.q()),
                                a.joint_speed / 3)
                sys.exit(f'Stopped: {r["why"]}')
        arm.move_joints(model.ik(model.tip_pose(arm.q()).translation + n * a.hover, -n, arm.q()), a.joint_speed)
    print(f'Ink cells per look: {" -> ".join(map(str, history))}. Took {time.time() - t0:.0f} s. Files in {a.out}/')


if __name__ == '__main__':
    main()
