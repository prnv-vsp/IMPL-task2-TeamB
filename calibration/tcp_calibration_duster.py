#!/usr/bin/env python3
"""Duster-pad touch-off on a KNOWN board plane.

The board plane comes from the camera calibration yaml (--board). Above it, an offset plane --offset (10 mm):
  1. joint move to 100 mm above the first touch point, then down to the offset plane
  2. at each point: descend along the normal at --speed until the force reaches --stop-force (10 N);
     the contact is where the final force rise starts (above --contact-force); then back up to the offset plane
  3. to the next point: a straight line IN the offset plane (it does not go up between the points)
  4. the plane through the 5 contacts is saved (Yash's and Pranav's formats, see below)
A descent that finds no force --below (10 mm) past the plane stops there with a message: the plane is supposed to be
right, so that means the pad offset is wrong or something else is.

Touch points: board centre + 4 points 25 % in from the markers; points beyond reach, too close to the base, near a
singularity or a joint limit are moved towards the centre (tcp_calibration.avoid_singular), and the lines between
them in the offset plane are checked the same way.

--pad-offset is the hand TCP -> pad face distance along TCP z. With the plane right, it must be right too: the pad
is held --offset above the board on the moves. MEASURE it (fingertip centre to pad face).

Output (--out, default calibration/duster_calibration.yaml): Yash's (board corners / edges / normal,
plane_normal_form) and Pranav's (T_base_drawing, marker_centres_base) formats. Every descent's samples are saved
in duster_touch_log/<time>/ next to it.

Real robot (Desk: Franka Hand as end effector, FCI on; always asks before moving):
  source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
  python3 tcp_calibration_duster.py --ip 172.16.0.2 --board ../erasebot/config/board_calibration.local.yaml \\
      --pad-offset <measured, m>
MuJoCo (fake pylibfranka; its duster is truly 31 mm):
  PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH python3 tcp_calibration_duster.py --ip fake --yes \\
      --board ../impedance_sim/calib/sim_board.yaml
"""
import argparse
import os
import sys
import time

import numpy as np

import calibration_sim as cal
import tcp_calibration as tc

PAD_OFFSET = 0.031     # m, hand TCP -> pad face from the CAD; MEASURE yours
HIGH = 0.10            # m above the plane: the first joint move comes in from here


def move_line(arm, delta, v_max, f_guard):
    """Straight line by `delta` (m, base frame), orientation held, min-jerk speed profile (zero speed and
    acceleration at both ends). If the force at the hand rises more than f_guard above its start value (the pad
    hit something), it brakes over 0.1 s and the script stops."""
    L = float(np.linalg.norm(delta))
    if L < 1e-4:
        return
    u, T = np.asarray(delta) / L, max(1.0, 1.875 * L / v_max)
    st = {'f0': None, 'stop': None, 'v': 0.0}

    def step(state, t):
        f = float(np.linalg.norm(state.O_F_ext_hat_K[:3]))
        st['f0'] = f if st['f0'] is None else st['f0']
        tau = min(t / T, 1.0)
        v = L / T * (30 * tau**2 - 60 * tau**3 + 30 * tau**4)
        if st['stop'] is None and f - st['f0'] > f_guard:
            st['stop'], st['v'] = t, v
        if st['stop'] is not None:
            v = st['v'] * max(0.0, 1.0 - (t - st['stop']) / 0.1)
        cmd = arm.fr.CartesianVelocities(list(u * v) + [0.0, 0.0, 0.0])
        cmd.motion_finished = tau >= 1.0 or (st['stop'] is not None and v <= 0.0)
        return cmd
    arm._run(lambda: arm.robot.start_cartesian_velocity_control(arm.fr.ControllerMode.CartesianImpedance), step)
    if st['stop'] is not None:
        sys.exit(f'Stopped a move in the offset plane: the force rose more than {f_guard:.0f} N (the pad hit '
                 'something). --pad-offset too short, or the board higher than the yaml says?')


def check_lines(model, targets, n, h, q_seed, step=0.01):
    """IK + singularity / joint-limit margins every `step` along the straight lines between the points at height h."""
    q = q_seed
    for (na, a), (nb, b) in zip(targets, targets[1:]):
        for s in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1)):
            q = model.ik(a + s * (b - a) + n * h, -n, q)
            if q is None:
                sys.exit(f'No IK on the line {na} -> {nb} in the offset plane')
            sig, lim, joint = tc.margins(model, q)
            if sig < tc.SIGMA_MIN or lim < tc.LIMIT_MARGIN:
                sys.exit(f'The line {na} -> {nb} in the offset plane passes near a singularity (min singular value '
                         f'{sig:.3f}) or a joint limit (joint {joint}, {np.degrees(lim):.0f} deg)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--board', default=os.path.join(cal.PROJECT, 'board_calibration.yaml'))
    ap.add_argument('--pad-offset', type=float, default=PAD_OFFSET,
                    help='hand TCP -> pad face along TCP z [m]; MEASURE it')
    ap.add_argument('--offset', type=float, default=0.010, help='offset plane: this far above the board plane [m]')
    ap.add_argument('--below', type=float, default=0.010,
                    help='a descent with no stop force this far past the board plane stops with a message [m]')
    ap.add_argument('--contact-force', type=float, default=1.0, help='the contact is where the force passes this [N]')
    ap.add_argument('--stop-force', type=float, default=10.0, help='press until this force [N]')
    ap.add_argument('--reflex-force', type=float, default=20.0,
                    help="libfranka's collision thresholds: contact above this, reflex stop above this + 5 N")
    ap.add_argument('--speed', type=float, default=0.002, help='descent speed [m/s]')
    ap.add_argument('--line-speed', type=float, default=0.02, help='top speed of the moves in the offset plane [m/s]')
    ap.add_argument('--joint-speed', type=float, default=0.15, help='fastest joint for the first move [rad/s]')
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--out', default=os.path.join(cal.PROJECT, 'duster_calibration.yaml'))
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: do not ask before moving')
    ap.add_argument('--ip', default='172.16.0.2')
    args = ap.parse_args()
    if args.yes and args.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')
    if not 0.001 <= args.speed <= 0.01 or not 0.005 <= args.line_speed <= 0.05:
        sys.exit('--speed 0.001..0.01 m/s, --line-speed 0.005..0.05 m/s')
    if not 0.003 <= args.offset <= 0.05 or not 0.0 <= args.below <= 0.05:
        sys.exit('--offset 0.003..0.05 m, --below 0..0.05 m')
    if not 0.2 <= args.contact_force < args.stop_force <= 15.0:
        sys.exit('need 0.2 <= --contact-force < --stop-force <= 15 N')
    if not args.stop_force + 2.0 <= args.reflex_force <= 30.0:
        sys.exit('--reflex-force must be at least 2 N above --stop-force and at most 30 N')

    corners, n, d = tc.load_board(args.board)
    tc.TRAVEL, tc.APPROACH, tc.OVERTRAVEL = args.offset, args.offset, args.below   # poses avoid_singular checks
    model = tc.Model(args.pad_offset, args.camera_side)
    arm = tc.FrankaArm(args, model)
    print('Singularity / joint-limit check of every pose (offset plane down to the floor):')
    targets = tc.avoid_singular(model, tc.touch_targets(corners), n, arm.q())
    check_lines(model, targets, n, args.offset, arm.q())
    p0 = targets[0][1]
    q_high = model.ik(p0 + n * HIGH, -n, arm.q())
    q_first = None if q_high is None else model.ik(p0 + n * args.offset, -n, q_high)
    if q_first is None:
        sys.exit(f'No IK above {targets[0][0]}')

    print(f'Touch points on the board plane (base frame), pad facing {np.round(-n, 4).tolist()}:')
    for name, p in targets:
        print(f'  {name:9s} {np.round(p, 4).tolist()}')
    print(f'Pad offset {args.pad_offset*1e3:.1f} mm below the hand TCP. Offset plane {args.offset*1e3:.0f} mm above the '
          f'board; moves between the points stay in it at up to {args.line_speed*1e3:.0f} mm/s. Descents at '
          f'{args.speed*1e3:.1f} mm/s until {args.stop_force:.0f} N (contact = where the force passes '
          f'{args.contact_force:.0f} N); none {args.below*1e3:.0f} mm past the plane -> stop.')
    if not args.yes and input('Duster held in the gripper, pad offset MEASURED, area clear, hand on the stop. '
                              'Start? The arm will move. [y/N] ').strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')

    log_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), 'duster_touch_log', time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(log_dir, exist_ok=True)
    pad = lambda: model.tip_pose(arm.q()).translation
    print(f'  to {HIGH*1e3:.0f} mm above {targets[0][0]}, then down to the offset plane ...', flush=True)
    arm.move_joints(q_high, args.joint_speed)
    arm.move_joints(q_first, args.joint_speed / 3)

    contacts, log = [], []
    for k, (name, p) in enumerate(targets):
        if k:
            print(f'  {name}: moving in the offset plane ...', flush=True)
            move_line(arm, p + n * args.offset - pad(), args.line_speed, args.stop_force)
        start = pad()
        print(f'  {name}: descending from {(n @ start + d)*1e3:+.1f} mm ...', flush=True)
        s, F = arm.descend(None, n, args.speed, args.stop_force, (n @ start + d) + args.below, lambda *_: None)
        base = tc.in_air_force(s, F)
        np.savez(os.path.join(log_dir, f'{k}_{name.split(" (")[0].replace(" ", "_")}.npz'),
                 s=s, F=F, start=start, n=n, start_above_plane=float(n @ start + d))
        hit = tc.find_contact(s, F - base, args.contact_force)
        f_peak = float(np.max(F - base))
        move_line(arm, start - pad(), args.line_speed / 2, 1e9)      # back up to the offset plane
        if hit is None or f_peak <= args.stop_force:
            sys.exit(f'{name}: no {args.stop_force:.0f} N down to {args.below*1e3:.0f} mm past the board plane '
                     f'(peak {f_peak:.1f} N). Pad offset measured? Duster tight in the gripper?')
        if hit[1] == 0:
            sys.exit(f'{name}: already pressing in the offset plane: the pad is longer than --pad-offset, or the '
                     'board higher than the yaml says')
        c = start - n * hit[0]
        contacts.append(c)
        log.append((name, c, base, f_peak))
        print(f'  {name:9s} contact at {np.round(c, 4).tolist()}  ({(n @ c + d)*1e3:+.2f} mm from the board plane; '
              f'peak {f_peak:.1f} N; in-air force {base:.2f} N)')
    print(f'  done, up to {HIGH*1e3:.0f} mm above the board ...', flush=True)
    move_line(arm, n * (HIGH - args.offset), args.line_speed, 1e9)

    C = np.array(contacts)
    nt, dt = tc.fit_plane(C, n)
    res = C @ nt + dt
    tilt = np.degrees(np.arccos(np.clip(nt @ n, -1, 1)))
    off_est = args.pad_offset + float(np.mean(C @ n + d))
    corners_t = corners - np.outer(corners @ nt + dt, nt)
    edges = cal.board_edges(corners_t)
    T_draw, _ = cal.drawing_frame(corners_t, nt, dt)

    print('\n================ Duster calibration done ================')
    print(f'Touched plane (pad offset {args.pad_offset*1e3:.1f} mm):')
    print(f'  {nt[0]:+.6f} x {nt[1]:+.6f} y {nt[2]:+.6f} z {dt:+.6f} = 0')
    print(f'  RMS residual of the 5 contacts: {np.sqrt(np.mean(res**2))*1e3:.2f} mm, '
          f'angle to the board plane: {tilt:.3f} deg, mean contact {np.mean(C @ n + d)*1e3:+.2f} mm from it')
    print(f'Pad offset estimate: {off_est*1e3:.1f} mm (if the yaml plane height is right)')
    for i, p in zip(cal.MARKER_IDS, corners_t):
        print(f'  P{i} = [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}]')

    import yaml
    out = {
        'tool': 'duster',
        'pad_offset_nominal': args.pad_offset,
        'pad_offset_estimate': float(off_est),
        'note': 'plane the pad face touched, for pad_offset_nominal: wipe with that offset on this plane',
        'board': {'frame': 'robot base, metres',
                  'corners': {int(i): p.tolist() for i, p in zip(cal.MARKER_IDS, corners_t)},
                  'edges': [{'from': int(e['from']), 'to': int(e['to']), 'length': e['length'],
                             'vector': e['vector'].tolist(), 'direction': e['direction'].tolist()} for e in edges],
                  'normal': nt.tolist()},
        'marker_centres_base': {int(i): p.tolist() for i, p in zip(cal.MARKER_IDS, corners_t)},
        'plane_normal_form': {'n': nt.tolist(), 'd': float(dt), 'equation': 'n . p + d = 0'},
        'T_base_drawing': T_draw.tolist(),
        'method': f'duster pad touched 5 points from {args.offset*1e3:.0f} mm above the board plane '
                  f'(pad offset {args.pad_offset*1e3:.1f} mm)',
        'contacts': [{'point': name, 'position': c.tolist(), 'from_board_plane_mm': float((n @ c + d) * 1e3),
                      'in_air_force_N': float(base), 'peak_force_N': fp} for name, c, base, fp in log],
        'residuals_mm': (res * 1e3).tolist(),
        'angle_to_board_plane_deg': float(tilt),
        'camera_board_file': os.path.abspath(args.board),
        'settings': {'offset_m': args.offset, 'contact_force_N': args.contact_force, 'stop_force_N': args.stop_force,
                     'speed_m_s': args.speed},
        'stamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(args.out, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(f'\nSaved {args.out}\nDescent samples: {log_dir}')


if __name__ == '__main__':
    main()
