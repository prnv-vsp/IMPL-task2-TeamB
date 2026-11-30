#!/usr/bin/env python3
"""Check the duster calibration: touch the board centre, slide 10 mm towards P0 at a constant 10 N, lift off.

Reads duster_calibration.yaml (tcp_calibration_duster.py): the touched plane and the pad offset it was measured with.
  1. joint move to 100 mm, then to --offset (10 mm) above the calibrated plane at the board centre
  2. one Cartesian velocity session (Cartesian impedance underneath):
       approach  down at <= --approach-speed; the force law takes over near the board
       press     force along the normal held at --force (10 N): v_down = gain * (F_target - F), rate-limited
       slide     once the force is steady for 1 s: --distance (10 mm) along the diagonal towards P0 in --slide-time,
                 the force law keeps running
       hold 1 s, then lift: up at 5 mm/s until 20 mm above the first contact, then stop
  3. report: pad height at the first contact (1 N) against the calibrated plane (should be ~0 mm: the calibration
     check), force mean / spread / min / max during the slide, distance slid. Samples saved next to --calib.
Safety: force above --force + 8 N -> brake and lift; libfranka's reflex above --reflex-force + 5 N; 60 s timeout.

Real robot:  python3 test_duster_force.py --ip 172.16.0.2
MuJoCo:      PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH python3 test_duster_force.py --ip fake --yes --calib <sim yaml>
"""
import argparse
import os
import sys
import time

import numpy as np
import yaml

import calibration_sim as cal
import tcp_calibration as tc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calib', default=os.path.join(cal.PROJECT, 'duster_calibration.yaml'))
    ap.add_argument('--force', type=float, default=10.0, help='force to hold along the normal [N]')
    ap.add_argument('--distance', type=float, default=0.010, help='slide this far towards P0 [m]')
    ap.add_argument('--slide-time', type=float, default=5.0, help='[s]')
    ap.add_argument('--offset', type=float, default=0.010, help='start this far above the calibrated plane [m]')
    ap.add_argument('--approach-speed', type=float, default=0.002, help='[m/s]')
    ap.add_argument('--gain', type=float, default=0.0005, help='force law: m/s per N of force error')
    ap.add_argument('--freeze-height', action='store_true',
                    help='freeze the height reached at --force during the slide; default: the force law keeps the '
                         'force at --force all the way (the height follows the board)')
    ap.add_argument('--slide-gain', type=float, default=2.0,
                    help='slide position feedback [1/s]: the commanded motion leads until the PAD has moved '
                         '--distance (friction holds it back against the soft Cartesian spring)')
    ap.add_argument('--reflex-force', type=float, default=20.0)
    ap.add_argument('--joint-speed', type=float, default=0.15)
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only')
    ap.add_argument('--ip', default='172.16.0.2')
    args = ap.parse_args()
    if args.yes and args.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')
    if not 2.0 <= args.force <= 15.0 or not 0.0 < args.distance <= 0.05 or not 0.003 <= args.offset <= 0.05:
        sys.exit('--force 2..15 N, --distance 0..0.05 m, --offset 0.003..0.05 m')

    y = yaml.safe_load(open(args.calib))
    n = np.array(y['plane_normal_form']['n'], float)
    d = float(y['plane_normal_form']['d'])
    pad_off = float(y['pad_offset_nominal'])
    corners = np.array([y['board']['corners'][i] for i in cal.MARKER_IDS], float)
    centre = corners.mean(axis=0)
    centre -= n * (n @ centre + d)                                   # on the calibrated plane
    u = corners[0] - centre
    u -= n * (n @ u)
    u /= np.linalg.norm(u)                                           # in the plane, towards P0

    model = tc.Model(pad_off, args.camera_side)
    arm = tc.FrankaArm(args, model)
    q_high = model.ik(centre + n * 0.10, -n, arm.q())
    q_start = None if q_high is None else model.ik(centre + n * args.offset, -n, q_high)
    if q_start is None:
        sys.exit('No IK above the board centre')
    sig, lim, joint = tc.margins(model, q_start)
    print(f'Calibration {args.calib}: pad offset {pad_off*1e3:.1f} mm, plane {np.round(n, 4).tolist()} d {d:+.4f}')
    print(f'Centre {np.round(centre, 4).tolist()}, slide {args.distance*1e3:.0f} mm towards P0 '
          f'(direction {np.round(u, 3).tolist()}) at {args.force:.0f} N. Pose margins: singular value {sig:.3f}, '
          f'joint {joint} {np.degrees(lim):.0f} deg from its limit.')
    if not args.yes and input('Duster in the gripper, area clear, hand on the stop. Start? The arm will move. [y/N] '
                              ).strip().lower() != 'y':
        sys.exit('aborted, the arm did not move')

    arm.move_joints(q_high, args.joint_speed)
    arm.move_joints(q_start, args.joint_speed / 3)

    A_MAX = 0.05                     # m/s^2: commanded acceleration limit (normal and slide)
    V_DOWN, V_UP = 0.005, 0.005      # m/s: force-law speed limits
    T_LP = 0.02                      # s: force low-pass
    V_SLIDE = 0.01                   # m/s: slide speed limit
    st = dict(phase='settle', t_phase=0.0, ok_since=None, vn=0.0, vt=0.0, f=None, base=[], base_val=None,
              p_contact=None, h_contact=None, p_slide0=None, n_from=None, abort=None)
    rec = []                          # t, phase, F, pad height, slid

    def pad_pos(state):
        """Pad face from the joint angles with our model (as the calibration did). NOT from O_T_EE: the robot's
        end-effector frame may be set elsewhere (e.g. the EraseBot UI's set_EE to its tool tip)."""
        if 'ee_diff' not in st:                                     # once: robot O_T_EE vs our hand TCP
            T = np.array(state.O_T_EE).reshape(4, 4, order='F')
            P = model.tip_pose(np.array(state.q))
            st['ee_diff'] = T[:3, 3] - (P.translation - P.rotation[:, 2] * pad_off)
        return model.tip_pose(np.array(state.q)).translation

    def step(state, t):
        dt = min(max(t - st.get('t_prev', t), 0.0), 0.005)
        st['t_prev'] = t
        p = pad_pos(state)
        raw = abs(float(np.array(state.O_F_ext_hat_K[:3]) @ n))
        st['f'] = raw if st['f'] is None else st['f'] + dt / T_LP * (raw - st['f'])
        ph = st['phase']
        if ph == 'settle':                                          # 0.3 s still: in-air force
            st['base'].append(raw)
            if t >= 0.3:
                st['base_val'] = float(np.median(st['base']))
                st['phase'], st['t_phase'] = 'approach', t
        F = st['f'] - (st['base_val'] or 0.0)
        h = float(n @ p + d)                                        # pad height above the calibrated plane
        if st['h_contact'] is None and st['base_val'] is not None and F > 1.0:
            st['h_contact'], st['p_contact'] = h, p.copy()
        if st['abort'] is None and F > args.force + 8.0:
            st['abort'] = f'force {F:.1f} N above {args.force + 8:.0f} N'
            st['phase'], st['t_phase'] = 'lift', t
        if t > 60.0 and st['phase'] not in ('lift', 'stop'):
            st['abort'] = st['abort'] or 'timeout 60 s'
            st['phase'], st['t_phase'] = 'lift', t
        ph = st['phase']

        # normal speed target (positive = down)
        if ph == 'settle':
            vn_t = 0.0
        elif ph in ('slide', 'hold') and args.freeze_height:
            vn_t = 0.0                                              # height frozen: slide parallel to the plane
        elif ph in ('approach', 'press', 'slide', 'hold'):
            vn_t = float(np.clip(args.gain * (args.force - F), -V_UP, V_DOWN))
            if st['h_contact'] is None:
                vn_t = min(vn_t, args.approach_speed)
        elif ph == 'lift':
            vn_t = -V_UP
            if st['h_contact'] is not None and h > st['h_contact'] + 0.02 or st['h_contact'] is None and t - st['t_phase'] > 3:
                st['phase'], st['t_phase'] = 'stop', t
        else:                                                       # stop
            vn_t = 0.0
        vn = st['vn'] + float(np.clip(vn_t - st['vn'], -A_MAX * dt, A_MAX * dt))
        st['vn'] = vn

        # phase changes and the slide velocity: min-jerk feed-forward + feedback on where the pad really is
        slid = 0.0 if st['p_slide0'] is None else float(u @ (p - st['p_slide0']))
        vt_t = 0.0
        if ph in ('approach', 'press'):
            steady = st['h_contact'] is not None and abs(F - args.force) < 1.0
            st['ok_since'] = (st['ok_since'] or t) if steady else None
            if st['h_contact'] is not None:
                st['phase'] = 'press'
            if st['ok_since'] is not None and t - st['ok_since'] >= 1.0:
                st['phase'], st['t_phase'], st['p_slide0'] = 'slide', t, p.copy()
        elif ph == 'slide':
            tau = min((t - st['t_phase']) / args.slide_time, 1.0)
            s_des = args.distance * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
            v_ff = args.distance / args.slide_time * (30 * tau**2 - 60 * tau**3 + 30 * tau**4)
            vt_t = float(np.clip(v_ff + args.slide_gain * (s_des - slid), -V_SLIDE, V_SLIDE))
            if tau >= 1.0 and abs(args.distance - slid) < 0.0003 or t - st['t_phase'] > args.slide_time + 10.0:
                st['phase'], st['t_phase'] = 'hold', t
        elif ph == 'hold':
            vt_t = float(np.clip(args.slide_gain * (args.distance - slid), -V_SLIDE, V_SLIDE))
            if t - st['t_phase'] >= 1.0:
                st['phase'], st['t_phase'] = 'lift', t
        vt = st['vt'] + float(np.clip(vt_t - st['vt'], -A_MAX * dt, A_MAX * dt))
        st['vt'] = vt

        rec.append((t, ph, F, h, slid))
        cmd = arm.fr.CartesianVelocities(list(-n * vn + u * vt) + [0.0, 0.0, 0.0])
        cmd.motion_finished = st['phase'] == 'stop' and abs(vn) < 1e-9 and abs(vt) < 1e-9
        return cmd

    arm._run(lambda: arm.robot.start_cartesian_velocity_control(arm.fr.ControllerMode.CartesianImpedance), step)
    arm.move_joints(q_high, args.joint_speed / 3)

    t = np.array([r[0] for r in rec]); ph = np.array([r[1] for r in rec])
    F = np.array([r[2] for r in rec]); H = np.array([r[3] for r in rec]); S = np.array([r[4] for r in rec])
    out = os.path.join(os.path.dirname(os.path.abspath(args.calib)), f'force_test_{time.strftime("%Y%m%d_%H%M%S")}.npz')
    np.savez(out, t=t, phase=ph, F=F, h=H, slid=S, n=n, d=d, u=u, pad_offset=pad_off)

    print('\n================ Force test ================')
    e = st.get('ee_diff', np.zeros(3))
    print(f"Robot's end-effector frame (O_T_EE) vs our hand TCP: {np.round(e*1e3, 1).tolist()} mm "
          f"(along the tool: {float(e @ -n)*1e3:+.1f} mm below). Heights below use our model.")
    if st['abort']:
        print(f'STOPPED EARLY: {st["abort"]}')
    # contact as the calibration finds it: start of the FINAL force rise (an in-air drift of ~1 N trips the
    # first-crossing value used live above)
    a = np.isin(ph, ['approach', 'press'])
    hit = tc.find_contact(H[a][0] - H[a], F[a], 1.0) if a.sum() > 10 else None
    h_c = None if hit is None or hit[1] == 0 else float(H[a][0] - hit[0])
    if h_c is None:
        print('No contact found.')
    else:
        print(f'Contact (start of the final force rise, 1 N) at {h_c*1e3:+.2f} mm from the calibrated plane '
              '(the calibration check: ~0 mm, within ~1-2 mm is good)')
        st['h_contact'] = h_c
    m = ph == 'slide'
    if m.any():
        held = (ph == 'slide') | (ph == 'hold')
        print(f'Slide: pad moved {S[held][-1]*1e3:.1f} mm of the commanded {args.distance*1e3:.0f} mm by the end of the hold '
              '(target: within 0.3 mm)')
        print(f'Pad squashed {(st["h_contact"] - H[m][0])*1e3:.1f} mm from the first contact (1 N) to the slide start')
        print(('Height frozen, parallel to the plane' if args.freeze_height else f'Constant {args.force:.0f} N') + f'; during the slide: force mean {F[m].mean():.2f} N, '
              f'std {F[m].std():.2f} N, min {F[m].min():.2f} N, max {F[m].max():.2f} N (target {args.force:.0f} N); '
              f'pad height {H[m].mean()*1e3:+.2f} mm (spread {np.ptp(H[m])*1e3:.2f} mm)')
    print(f'Samples: {out}')


if __name__ == '__main__':
    main()
