#!/usr/bin/env python3
"""Duster-pad touch-off: tcp_calibration.py's method with the duster in the gripper.

Input: board_calibration.yaml (camera board calibration) and the duster held in the gripper
attachments (handle end against the lip, pad facing away from the hand), with a NOMINAL pad
offset --pad-offset = hand TCP -> pad face along TCP z. Default 31 mm from the CAD, the same as
impedance_sim/config.py DUSTER_PAD_BELOW_TCP: wipe with the same value you touch with.

Same moves, force stop and contact detection as tcp_calibration.py (imported from it):
5 points (board centre + 4 points 25 % in from the markers), pad held flat (TCP z along the
camera plane's -normal), joint moves to 80 mm and 30 mm above each point, then a Cartesian
velocity descent at --speed along the normal; contact = first point above --contact-force of
the final force rise, stop above --stop-force; libfranka's reflex as a second stopper.

Result: the plane the pad face really meets, for the NOMINAL pad offset. An offset error moves all
5 contacts by the same amount, so wiping with the nominal offset on this plane is right. Saved in
a file that both formats read:
  * Yash's   (board corners / edges / normal, plane_normal_form)
  * Pranav's (T_base_drawing, marker_centres_base) -> impedance_sim run_real.py / run_sim.py --calib
The pad-offset estimate (nominal + the mean contact's distance to the camera plane) is only as good
as the camera plane's height; wiping does not need it.

The robot model (IK, board-collision check of the moves in the air) stands in for the duster
with tcp_calibration.py's pen: a 16 mm cylinder of length --pad-offset along TCP z.

Real robot (pylibfranka; Desk: Franka Hand as end effector, FCI on; always asks before moving):
  source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
  python3 tcp_calibration_duster.py --ip 172.16.0.2 --board board_calibration.yaml
MuJoCo (Yash's fake pylibfranka on Pranav's sim; its default tool is the duster, truly 31 mm):
  PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH python3 tcp_calibration_duster.py --ip fake \\
      --board ../impedance_sim/calib/sim_board.yaml   # FAKE_FRANKA_VIEW=1
"""
import argparse
import os
import sys
import time

import numpy as np

import calibration_sim as cal
import tcp_calibration as tc

PAD_OFFSET = 0.031     # m, hand TCP -> pad face from the CAD (= impedance_sim DUSTER_PAD_BELOW_TCP)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--board', default=os.path.join(cal.PROJECT, 'board_calibration.yaml'))
    ap.add_argument('--pad-offset', type=float, default=PAD_OFFSET,
                    help='nominal hand TCP -> pad face along TCP z [m]; wipe with the same value')
    ap.add_argument('--contact-force', type=float, default=1.0, help='force along the normal that counts as contact [N]')
    ap.add_argument('--stop-force', type=float, default=10.0, help='stop the descent above this force [N]')
    ap.add_argument('--reflex-force', type=float, default=20.0,
                    help="libfranka's collision thresholds: contact above this, reflex stop above this + 5 N")
    ap.add_argument('--speed', type=float, default=0.002, help='descent speed [m/s]; slower = smaller impact force')
    ap.add_argument('--joint-speed', type=float, default=0.15, help='fastest joint for the moves between points [rad/s]')
    ap.add_argument('--start-above', type=float, default=0.10,
                    help='start each descent this far above the camera plane [m]; it then goes down until it '
                         'feels the board, so the camera plane height and the pad length need not be right')
    ap.add_argument('--near', type=float, default=0.015,
                    help='after the first contact, the other descents start this far above the plane estimated '
                         'from the contacts so far, then go down until the stop force [m]')
    ap.add_argument('--max-below', type=float, default=0.06,
                    help='give up this far below the camera plane without contact [m]')
    ap.add_argument('--plane-shift', type=float, default=0.0,
                    help='raise the PLANNED board plane by this much along its normal [m], e.g. 0.035 when the '
                         'contacts come out ~+30 mm from the camera plane (the camera plane is too low)')
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--out', default=os.path.join(cal.PROJECT, 'duster_calibration.yaml'))
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: do not ask before moving')
    ap.add_argument('--ip', default='172.16.0.2')
    args = ap.parse_args()
    if not 0.001 <= args.speed <= 0.02:
        sys.exit('--speed is in m/s, between 0.001 and 0.02')
    if not 0.2 <= args.contact_force < args.stop_force <= 10.0:
        sys.exit('need 0.2 <= --contact-force < --stop-force <= 10 N')
    if not args.stop_force + 2.0 <= args.reflex_force <= 30.0:
        sys.exit('--reflex-force must be at least 2 N above --stop-force and at most 30 N')

    if args.yes and args.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')

    if not 0.005 <= args.near <= 0.05:
        sys.exit('--near is in metres, between 0.005 and 0.05')
    if not 0.03 <= args.start_above <= 0.20 or not 0.0 <= args.max_below <= 0.10:
        sys.exit('need 0.03 <= --start-above <= 0.20 m and 0 <= --max-below <= 0.10 m')
    tc.APPROACH, tc.OVERTRAVEL = args.start_above, args.max_below   # descent: start high, stop on the force
    tc.TRAVEL = max(tc.TRAVEL, args.start_above + 0.03)             # moves between points stay above it

    corners, n, d = tc.load_board(args.board)
    if not -0.02 <= args.plane_shift <= 0.06:
        sys.exit('--plane-shift is in metres, between -0.02 and 0.06')
    # plan on the shifted plane; contacts are still reported against the camera plane (n, d)
    targets = tc.touch_targets(corners + args.plane_shift * n)
    model = tc.Model(args.pad_offset, args.camera_side)
    arm = tc.FrankaArm(args, model)
    contacts, log = [], []

    print('Singularity / joint-limit check of every pose (above each point, the whole descent):')
    targets = tc.avoid_singular(model, targets, n, arm.q())
    plan = tc.plan_touches(model, targets, n, arm.q())
    print(f'Touch points (base frame), pad facing {np.round(-n, 4).tolist()}:')
    for name, p, *_ in plan:
        print(f'  {name:9s} {np.round(p, 4).tolist()}')
    print(f'Nominal pad offset {args.pad_offset*1e3:.1f} mm below the hand TCP. Descent from '
          f'{tc.APPROACH*1e3:.0f} mm above the camera plane at {args.speed*1e3:.1f} mm/s. Contact = first point above '
          f'{args.contact_force:.1f} N; stop above {args.stop_force:.1f} N or {tc.OVERTRAVEL*1e3:.0f} mm past the plane.')
    if args.plane_shift:
        print(f'Planned plane raised {args.plane_shift*1e3:+.0f} mm above the camera plane (--plane-shift).')
    if not args.yes and input('Duster held in the gripper, area clear, hand on the stop. Start? The arm will move. [y/N] '
             ).strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')

    for name, p, q_up, q_app, line in plan:
        s_max = tc.APPROACH + tc.OVERTRAVEL                         # first point: from --start-above down
        if contacts:                                                 # estimated plane from the contacts so far
            Ck = np.array(contacts)
            if len(Ck) >= 3:                                         # fitted plane: picks up the real tilt
                nk, dk = tc.fit_plane(Ck, n)
                h_est = -(nk @ p + dk) / (nk @ n)                    # its height above p (p is on the camera plane)
            else:                                                    # parallel to the camera plane, mean height
                h_est = float(np.mean(Ck @ n + d))
            h0 = min(h_est + args.near, tc.APPROACH)                 # start --near above it ...
            q_near = model.ik(p + n * h0, -n, q_app)
            if q_near is not None:
                q_app, s_max = q_near, h0 + tc.OVERTRAVEL            # ... and go until the stop force (or the floor)
        print(f'  {name}: moving above it ...', flush=True)
        arm.move_joints(q_up, args.joint_speed)
        arm.move_joints(q_app, args.joint_speed / 3)
        print(f'  {name}: descending {s_max*1e3:.0f} mm at most ...', flush=True)
        pad0 = model.tip_pose(arm.q()).translation                  # nominal pad centre
        s, F = arm.descend(line, n, args.speed, args.stop_force, s_max, lambda *_: None)
        base = tc.in_air_force(s, F)
        hit = tc.find_contact(s, F - base, args.contact_force)
        arm.move_joints(q_app, args.joint_speed / 3)                 # back up first, then judge
        f_peak = float(np.max(F - base))
        if hit is None or f_peak <= args.stop_force:                 # did not stop on force
            arm.move_joints(q_up, args.joint_speed / 3)
            sys.exit(f'{name}: no contact within {s_max*1e3:.0f} mm of descent. Is the duster in the gripper? '
                     'Board lower than expected: raise --max-below (first point) or --near (the others).')
        c = pad0 - n * hit[0]
        contacts.append(c)
        log.append((name, c, base, f_peak))
        if hit[1] == 0:
            sys.exit(f'{name}: already pressing at the start of the descent: raise --start-above (first point) '
                     'or --near (the others; the board is tilted more than the camera says)')
        print(f'  {name:9s} contact at {np.round(c, 4).tolist()}  ({(n @ c + d)*1e3:+.2f} mm from the camera plane; '
              f'peak {f_peak:.1f} N; in-air force {base:.2f} N)')
        arm.move_joints(q_up, args.joint_speed / 3)

    C = np.array(contacts)
    nt, dt = tc.fit_plane(C, n)
    res = C @ nt + dt
    tilt = np.degrees(np.arccos(np.clip(nt @ n, -1, 1)))
    off_est = args.pad_offset + float(np.mean(C @ n + d))
    corners_t = corners - np.outer(corners @ nt + dt, nt)
    edges = cal.board_edges(corners_t)
    T_draw, _ = cal.drawing_frame(corners_t, nt, dt)

    print('\n================ Duster calibration done ================')
    print(f'Touched plane (for the NOMINAL pad offset {args.pad_offset*1e3:.1f} mm):')
    print(f'  {nt[0]:+.6f} x {nt[1]:+.6f} y {nt[2]:+.6f} z {dt:+.6f} = 0')
    print(f'  RMS residual of the 5 contacts: {np.sqrt(np.mean(res**2))*1e3:.2f} mm, '
          f'angle to the camera plane: {tilt:.3f} deg, offset at the centre: {(n @ C[0] + d)*1e3:+.2f} mm')
    print(f'Pad offset estimate: {off_est*1e3:.1f} mm (mean of the 5 contacts; only as good as the camera plane height; wiping does not need it)')
    for i, p in zip(cal.MARKER_IDS, corners_t):
        print(f'  P{i} = [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}]')

    import yaml
    out = {
        'tool': 'duster',
        'pad_offset_nominal': args.pad_offset,
        'pad_offset_estimate': float(off_est),
        'note': 'plane for the NOMINAL pad offset: wipe with pad_offset_nominal on this plane',
        'board': {'frame': 'robot base, metres',
                  'corners': {int(i): p.tolist() for i, p in zip(cal.MARKER_IDS, corners_t)},
                  'edges': [{'from': int(e['from']), 'to': int(e['to']), 'length': e['length'],
                             'vector': e['vector'].tolist(), 'direction': e['direction'].tolist()} for e in edges],
                  'normal': nt.tolist()},
        'marker_centres_base': {int(i): p.tolist() for i, p in zip(cal.MARKER_IDS, corners_t)},
        'plane_normal_form': {'n': nt.tolist(), 'd': float(dt), 'equation': 'n . p + d = 0'},
        'T_base_drawing': T_draw.tolist(),
        'method': f'duster pad touched 5 points (nominal pad offset {args.pad_offset*1e3:.1f} mm)',
        'contacts': [{'point': name, 'position': c.tolist(), 'from_camera_plane_mm': float((n @ c + d) * 1e3),
                      'in_air_force_N': float(base), 'peak_force_N': fp} for name, c, base, fp in log],
        'residuals_mm': (res * 1e3).tolist(),
        'angle_to_camera_plane_deg': float(tilt),
        'camera_board_file': os.path.abspath(args.board),
        'settings': {'contact_force_N': args.contact_force, 'stop_force_N': args.stop_force, 'speed_m_s': args.speed},
        'stamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(args.out, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
