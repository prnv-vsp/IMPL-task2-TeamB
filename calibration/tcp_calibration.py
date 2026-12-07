#!/usr/bin/env python3
"""Pen-tip (TCP) calibration by touching the board, after the camera board calibration.

Input: board_calibration.yaml (calibration_sim.py / calibration_real.py) and the pen held in
the gripper along the TCP z axis (pen case A) with a NOMINAL length --pen-length.

For 5 points on the board (the centre + 4 points 25 % in from the marker corners):
  1. go above the point with the pen along the board normal (travel 80 mm, approach 30 mm),
  2. move down along the normal at --speed (default 2 mm/s), logging the travel s and the
     force along the normal F (minus its in-air value, taken over the first 5 mm),
  3. STOP as soon as F > --stop-force (default 3 N), or 15 mm past the camera plane
     (= no contact: the script stops with an error),
  4. contact = the first point with F > --contact-force (default 1 N) of the final,
     continuous rise (a single in-air noise spike above 1 N is not a contact),
  5. go back up.
All three forces are tunable. On the real robot libfranka's own collision reflex
(--reflex-force, default 10 N) is a second stopper in case the script's stop fails.

Results:
  * touched plane = least-squares plane through the 5 contact points (robot positions,
    ~0.1 mm), expressed for the NOMINAL pen tip. A pen-length error moves all 5 contacts by
    the same amount, so drawing with the nominal TCP on this plane is right.
  * pen length estimate = nominal + (centre contact's distance to the camera plane): only as
    good as the camera plane's height (a few mm).
  * the 4 board corners projected onto the touched plane, the 4 edges and the normal,
saved to tcp_calibration.yaml.

Simulation (the sim has no contact physics: the force comes from a spring model that uses
the sim's TRUE pen length and board, which the calibration does not know):
  ros2 launch sim/sim.launch.py pen_case:=A pen_length:=0.145      # true pen 145 mm
  python3 tcp_calibration.py --sim --yes --pen-length 0.150 --board board_calibration.yaml
  RViz (MarkerArray /board_markers): yellow = targets, green = contacts, the fitted plane,
  its normal (blue arrow) and the live force while touching.

Real robot (pylibfranka; lab PC with the real-time kernel; Desk: FCI on; always asks):
  python3 tcp_calibration.py --ip 172.16.0.2 --pen-length 0.150 --board board_calibration.yaml
  The descent runs under the FR3's Cartesian impedance controller (softened to 1000 N/m),
  the force is the FR3's own estimate O_F_ext_hat_K. Keep a hand on the external stop.
"""
import argparse
import os
import sys
import time

import numpy as np
import pinocchio as pin

import calibration_sim as cal

HAND_TCP_FROM_FLANGE = 0.1034                       # flange -> Franka Hand TCP [m], fixed by Franka

APPROACH = 0.030       # m above the camera plane where the slow descent starts
TRAVEL = 0.080         # m above the plane when moving between points
OVERTRAVEL = 0.015     # m past the camera plane before giving up
REACH = 0.78           # m from the robot base: further touch points are pulled in (as erasebot)
REACH_MIN = 0.42       # m (horizontal) from the robot base: closer touch points are moved out towards the centre
                       # (closer, the arm folds up: joint 4 came within 8 deg of its limit and a joint reflex hit)
APPROACH_HIGH = 0.08   # m: the highest pose above a touch point (the joint move there)
INSET = 0.25           # touch points: this fraction of the way from each corner to the centre
BASELINE_S = 0.005     # m, force samples in the first 5 mm of travel give the in-air value
STEP = 0.001           # m, IK waypoint spacing along the descent (simulation)
CONFIRM = 10           # samples after a contact candidate whose median must also be above the contact force

# simulation force model (stand-in for the pen holder's spring + the FR3's force estimate)
SIM_K = 2000.0         # N/m
SIM_OFFSET = 0.8       # N, the estimate's offset in air
SIM_NOISE = 0.3        # N, std


# ----------------------------------------------------------------------------- geometry + detection
def load_board(path):
    import yaml
    with open(path) as f:
        y = yaml.safe_load(f)
    if 'board' not in y:
        sys.exit(f'{path} has no "board" section: run the camera calibration again with the current scripts')
    corners = np.array([y['board']['corners'][i] for i in cal.MARKER_IDS], float)
    n = np.array(y['plane_normal_form']['n'], float)
    d = float(y['plane_normal_form']['d'])
    return corners, n, d


BOARD_MARGIN = 0.05    # m: the model board reaches this far past the marker corners


def board_xacro_args(corners):
    """Put the model's collision board where the calibrated board is: a flat plate under the marker corners
    (top at the lowest corner, so a tilted board is never above the real one), BOARD_MARGIN past them.
    Without this the model has the fixed board of the URDF (z -10 mm, x -0.50..0.90, y -1.00..-0.10)."""
    lo, hi = corners[:, :2].min(axis=0) - BOARD_MARGIN, corners[:, :2].max(axis=0) + BOARD_MARGIN
    z = corners[:, 2].min()
    print(f'Model board (collision check): top at z {z*1e3:.1f} mm, x {lo[0]:.3f}..{hi[0]:.3f} m, '
          f'y {lo[1]:.3f}..{hi[1]:.3f} m (board corners z {corners[:, 2].min()*1e3:.1f}..'
          f'{corners[:, 2].max()*1e3:.1f} mm)')
    return (f'board_z:={z}', f'board_x_min:={lo[0]}', f'board_x_max:={hi[0]}',
            f'board_y_min:={lo[1]}', f'board_y_max:={hi[1]}')


def touch_targets(corners, reach=REACH, reach_min=REACH_MIN):
    """Centre + 25 % in from each marker. A point whose pose 80 mm above the board is further than `reach` from
    the robot base is pulled in towards the centre (as erasebot/robot/touch.py): the FR3 reaches ~0.855 m."""
    c = corners.mean(axis=0)
    up = np.cross(corners[1] - corners[0], corners[3] - corners[0])
    up = up / np.linalg.norm(up) * (1 if up[2] > 0 else -1)
    far = lambda p: np.linalg.norm(p + APPROACH_HIGH * up) > reach or np.linalg.norm(p[:2]) < reach_min
    out = [('centre', c)]
    for i, m in zip(cal.MARKER_IDS, corners):
        p, name = m + INSET * (c - m), f'near P{i}'
        if far(p):
            lo, hi = 0.0, 1.0                                    # fraction of the way to the centre
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if not far(p + mid * (c - p)) else (mid, hi)
            p, name = p + hi * (c - p), f'near P{i} (moved: reach)'
        out.append((name, p))
    return out


def fit_plane(P, n_ref):
    """Least-squares plane through the points (SVD); normal on the side of n_ref."""
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c)[2][-1]
    if n @ n_ref < 0:
        n = -n
    return n, -n @ c


def in_air_force(s, F):
    m = s < BASELINE_S
    return float(np.median(F[m])) if np.any(m) else float(F[0])


def find_contact(s, F, f_contact, confirm=CONFIRM):
    """Travel s where the FINAL force rise starts (in-air value removed): the last sample at or below f_contact
    before the force climbs to the stop, interpolated to f_contact. A force that starts high and settles at the
    start of the descent (the arm's estimate after a move) is not a contact; a bounce of up to `confirm` samples
    is smoothed out by a running median. Returns (s_contact, index), (s[0], 0) when it pressed from the start,
    or None when the descent did not end above f_contact."""
    s, F = np.asarray(s, float), np.asarray(F, float)
    if len(F) == 0:
        return None
    k = 2 * (confirm // 2) + 1
    Fm = (np.median(np.lib.stride_tricks.sliding_window_view(np.pad(F, k // 2, mode='edge'), k), axis=1)
          if len(F) >= k else F)
    if Fm[-1] <= f_contact:
        return None
    below = np.nonzero(Fm <= f_contact)[0]
    if len(below) == 0:
        return s[0], 0                          # already pressing when the descent started
    i = int(below[-1]) + 1
    s0, s1, f0, f1 = s[i - 1], s[i], F[i - 1], F[i]
    if f1 != f0 and f0 <= f_contact < f1:
        return s0 + (f_contact - f0) / (f1 - f0) * (s1 - s0), i
    return s1, i


class Model:
    """Our FR3 model with the pen along TCP z; IK for the pen tip."""

    def __init__(self, pen_length, camera_side, corners=None):
        self.r = cal.Robot(pen_case='A', camera_side=camera_side, pen_length=pen_length,
                           xacro_args=() if corners is None else board_xacro_args(corners))
        self.tip = self.r.model.getFrameId('pen_tip')

    def tip_pose(self, q):
        pin.framesForwardKinematics(self.r.model, self.r.data, self.r.full_q(q))
        return self.r.data.oMf[self.tip].copy()

    def ik(self, p, axis, seed):
        """Joint angles that put the pen tip at p with the pen pointing along axis (yaw free)."""
        q = np.array(seed, float)
        for _ in range(500):
            T = self.tip_pose(q)
            e = np.r_[p - T.translation, np.cross(T.rotation[:, 2], axis)]
            if np.linalg.norm(e) < 1e-6:
                break
            J = pin.computeFrameJacobian(self.r.model, self.r.data, self.r.full_q(q), self.tip,
                                         pin.LOCAL_WORLD_ALIGNED)[:, self.r.arm_idx]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-5 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.1 * (seed - q))
            q = np.clip(q + np.clip(dq, -0.1, 0.1), self.r.lo, self.r.hi)
        return q if np.linalg.norm(e) < 1e-4 else None

    def path_clear(self, q0, q1, steps=40):
        return not any(self.r.hits_board(q0 + s * (q1 - q0)) for s in np.linspace(0, 1, steps))


# ----------------------------------------------------------------------------- simulation backend
class SimArm:
    """ROS 2 sim (sim/sim.launch.py): position-following mock hardware, spring-model force."""

    def __init__(self, args, model):
        import rclpy
        from rclpy.node import Node
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState
        from control_msgs.action import FollowJointTrajectory
        from visualization_msgs.msg import MarkerArray
        self.rclpy, self.model, self.args = rclpy, model, args
        rclpy.init()
        self.node = Node('tcp_calibration')
        self.js = None
        self.node.create_subscription(JointState, '/joint_states', self._on_js, 50)
        self.client = ActionClient(self.node, FollowJointTrajectory, '/fr3_arm_controller/follow_joint_trajectory')
        self.pub = self.node.create_publisher(MarkerArray, '/board_markers', 10)
        self.rng = np.random.default_rng(1)
        self.spin_until(lambda: self.js is not None, 10, '/joint_states (is sim/sim.launch.py running?)')
        if not self.client.wait_for_server(timeout_sec=10):
            sys.exit('No /fr3_arm_controller/follow_joint_trajectory action server')

    def _on_js(self, m):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in cal.ARM_JOINTS):
            self.js = (np.array([pos[j] for j in cal.ARM_JOINTS]), time.time())

    def spin_until(self, cond, timeout, what):
        t0 = time.time()
        while not cond():
            self.rclpy.spin_once(self.node, timeout_sec=0.01)
            if time.time() - t0 > timeout:
                sys.exit(f'Timed out waiting for {what}')

    def q(self):
        return self.js[0].copy()

    def force(self, q):
        """Spring model: TRUE pen tip below the TRUE (flat) board -> force along the normal."""
        T = self.model.tip_pose(q)
        tip_true = T.translation - T.rotation[:, 2] * (self.args.pen_length - self.args.sim_true_pen_length)
        pen = max(0.0, self.args.sim_board_z - tip_true[2])
        return SIM_K * pen + SIM_OFFSET + self.rng.normal(0, SIM_NOISE)

    def _send(self, points):
        """points: list of (q, t). Returns the goal handle."""
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = cal.ARM_JOINTS
        for q, t in points:
            g.trajectory.points.append(JointTrajectoryPoint(
                positions=list(map(float, q)), time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
        g.trajectory.points[-1].velocities = [0.0] * 7
        fut = self.client.send_goal_async(g)
        self.spin_until(fut.done, 10, 'goal acceptance')
        if not fut.result().accepted:
            sys.exit('trajectory rejected')
        return fut.result()

    def move_joints(self, q1, speed):
        q0 = self.q()
        T = max(1.0, 1.875 * np.max(np.abs(q1 - q0)) / speed)
        res = self._send([(q1, T)]).get_result_async()
        self.spin_until(res.done, T + 15, 'the move')
        self.spin_until(lambda: time.time() - self.js[1] < 0.05, 2, 'fresh joint states')

    def descend(self, line, n, speed, f_stop, s_max, show):
        """line: joint angles every STEP along the descent. Returns (s, F) raw samples."""
        h = self._send([(q, 0.2 + k * STEP / speed) for k, q in enumerate(line)])
        tip0 = self.model.tip_pose(line[0]).translation
        s_log, f_log, last, t_show = [], [], None, 0.0
        try:
            while True:
                self.rclpy.spin_once(self.node, timeout_sec=0.01)
                if self.js[1] == last:
                    continue
                last = self.js[1]
                q = self.js[0]
                s = (tip0 - self.model.tip_pose(q).translation) @ n
                F = self.force(q)
                s_log.append(s)
                f_log.append(F)
                base = in_air_force(np.array(s_log), np.array(f_log))
                if time.time() - t_show > 0.1:
                    show(s, F - base)
                    t_show = time.time()
                if F - base > f_stop or s > s_max:          # STOPPER
                    break
        finally:                                           # stop the arm on every exit path
            c = h.cancel_goal_async()
            self.spin_until(c.done, 5, 'stopping the descent')
        show(s_log[-1], f_log[-1] - base)
        return np.array(s_log), np.array(f_log)

    def publish(self, markers):
        from visualization_msgs.msg import MarkerArray
        self.pub.publish(MarkerArray(markers=markers))
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


# ----------------------------------------------------------------------------- real robot backend
class FrankaArm:
    """pylibfranka: smooth joint moves, and a guarded descent under Cartesian impedance."""

    def __init__(self, args, model):
        import pylibfranka as fr
        self.fr, self.model = fr, model
        self.monitors = []                                       # callables(state), every 1 kHz tick
        rt = fr.RealtimeConfig.kEnforce if 'PREEMPT_RT' in os.uname().version else fr.RealtimeConfig.kIgnore
        if rt == fr.RealtimeConfig.kIgnore:
            print('WARNING: no real-time kernel. The 1 kHz loop may break off with a communication error; '
                  'use the lab PC.')
        print(f'Connecting to the robot at {args.ip} ...')
        self.robot = fr.Robot(args.ip, rt)
        # second stopper: libfranka's own reflex stops the robot above these contact forces/torques
        f = args.reflex_force
        self.robot.set_collision_behavior([20.0] * 7, [25.0] * 7, [f] * 6, [f + 5.0] * 6)
        self.robot.set_joint_impedance([3000.0, 3000.0, 3000.0, 2500.0, 2500.0, 2000.0, 2000.0])
        # softer than the default -> gentler contact during the descent
        self.robot.set_cartesian_impedance([1000.0, 1000.0, 1000.0, 150.0, 150.0, 150.0])

    def q(self):
        return np.array(self.robot.read_once().q)

    def publish(self, markers):
        pass

    def close(self):
        pass

    def _run(self, start, step):
        """1 kHz loop; step(state, t) -> command with .motion_finished."""
        ctrl = start()
        t = 0.0
        try:
            while True:
                state, dur = ctrl.readOnce()
                t += dur.to_sec()
                for watch in self.monitors:                       # e.g. force_display.ForceDisplay
                    watch(state)
                cmd = step(state, t)
                ctrl.writeOnce(cmd)
                if cmd.motion_finished:
                    break
        except Exception as e:
            print(f'Robot error: {e}\nTrying automatic error recovery ...')
            try:
                self.robot.automatic_error_recovery()
            except Exception as e2:
                print(f'recovery failed: {e2} (use Desk)')
            sys.exit('stopped after a robot error')

    def move_joints(self, q1, speed):
        q1 = np.asarray(q1)
        st = {}

        def step(state, t):
            if 'q0' not in st:
                st['q0'] = np.array(state.q_d)
                st['T'] = max(1.0, 1.875 * np.max(np.abs(q1 - st['q0'])) / speed)
            tau = min(t / st['T'], 1.0)
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5              # minimum jerk, zero end speed
            cmd = self.fr.JointPositions(list(st['q0'] + s * (q1 - st['q0'])))
            cmd.motion_finished = tau >= 1.0
            return cmd
        self._run(lambda: self.robot.start_joint_position_control(self.fr.ControllerMode.JointImpedance), step)

    def descend(self, line, n, speed, f_stop, s_max, show):
        st = {'stop_t': None, 's': [], 'F': [], 'air': []}
        RAMP, BRAKE = 0.5, 0.2                                   # s: speed up / brake ramps
        HOLD = 0.3                                               # s: zero-velocity hold, arm settles after the joint move
        A_MAX = speed / 0.15                                     # m/s^2: hard limit on the commanded acceleration

        def step(state, t):
            T = np.array(state.O_T_EE).reshape(4, 4, order='F')   # libfranka: column-major
            if 'p0' not in st:
                st['p0'] = T[:3, 3].copy()
            s = (st['p0'] - T[:3, 3]) @ n
            F = abs(np.array(state.O_F_ext_hat_K[:3]) @ n)       # force along the normal
            if s < BASELINE_S:
                st['air'].append(F)
            st['s'].append(s)
            st['F'].append(F)
            base = st['air'][len(st['air']) // 2] if st['air'] else F
            if st['stop_t'] is None and (F - base > f_stop or s > s_max):   # STOPPER
                st['stop_t'] = t
            if st['stop_t'] is None:
                v_t = speed * min(max(t - HOLD, 0.0) / RAMP, 1.0)
            else:
                v_t = speed * max(0.0, 1.0 - (t - st['stop_t']) / BRAKE)
            # rate-limit what is really sent, so a late cycle or a force jump never steps the velocity
            dt = min(t - st.get('t_prev', t), 0.005)
            st['t_prev'] = t
            v = st.get('v', 0.0)
            v += float(np.clip(v_t - v, -A_MAX * dt, A_MAX * dt))
            st['v'] = v
            cmd = self.fr.CartesianVelocities(list(-n * v) + [0.0, 0.0, 0.0])
            cmd.motion_finished = st['stop_t'] is not None and t - st['stop_t'] >= BRAKE and v <= 1e-9
            return cmd
        self._run(lambda: self.robot.start_cartesian_velocity_control(self.fr.ControllerMode.CartesianImpedance), step)
        s, F = np.array(st['s']), np.array(st['F'])
        show(s[-1], F[-1] - in_air_force(s, F))
        return s, F


# ----------------------------------------------------------------------------- RViz markers
def make_markers(targets, contacts, plane=None, text=None):
    from visualization_msgs.msg import Marker
    from geometry_msgs.msg import Point
    out = []

    def mk(i, typ, rgba, scale, pos=None):
        m = Marker()
        m.header.frame_id, m.ns, m.id, m.type, m.action = 'base', 'tcp_calibration', i, typ, Marker.ADD
        m.color.r, m.color.g, m.color.b, m.color.a = map(float, rgba)
        m.scale.x, m.scale.y, m.scale.z = map(float, scale)
        m.pose.orientation.w = 1.0
        if pos is not None:
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
        out.append(m)
        return m
    for k, (_, p) in enumerate(targets):
        mk(k, Marker.SPHERE, (1.0, 0.85, 0.0, 0.9), (0.008,) * 3, p)
    for k, p in enumerate(contacts):
        mk(10 + k, Marker.SPHERE, (0.1, 0.9, 0.2, 1.0), (0.012,) * 3, p)
    if plane is not None:
        n, centre, size = plane
        x = np.cross([0.0, 1.0, 0.0], n)
        x /= np.linalg.norm(x)
        q = pin.Quaternion(np.c_[x, np.cross(n, x), n])
        m = mk(20, Marker.CUBE, (0.1, 0.9, 0.2, 0.25), (size[0], size[1], 0.0005), centre)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q.x, q.y, q.z, q.w
        a = mk(21, Marker.ARROW, (0.1, 0.5, 1.0, 1.0), (0.006, 0.012, 0.02))
        a.points = [Point(**dict(zip('xyz', map(float, centre)))),
                    Point(**dict(zip('xyz', map(float, centre + 0.12 * n))))]
    if text:
        t = mk(30, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.03), targets[0][1] + [0, 0, 0.25])
        t.text = text
    return out


# ----------------------------------------------------------------------------- main
SIGMA_MIN = 0.10                # smallest singular value of the pad Jacobian (FR3 over the board: ~0.13-0.21)
LIMIT_MARGIN = np.radians(15)   # every joint at least this far from its limit


def margins(model, q):
    """(smallest singular value of the 6x7 pad Jacobian, smallest joint-limit distance [rad], that joint 1..7)."""
    J = pin.computeFrameJacobian(model.r.model, model.r.data, model.r.full_q(q), model.tip,
                                 pin.LOCAL_WORLD_ALIGNED)[:, model.r.arm_idx]
    lim = np.minimum(q - model.r.lo, model.r.hi - q)
    return float(np.linalg.svd(J, compute_uv=False)[-1]), float(np.min(lim)), int(np.argmin(lim)) + 1


def _poses(model, p, n, seed, step=0.005):
    """Joint angles above p, at the descent start and every `step` down the descent, or None (no IK)."""
    q_up = model.ik(p + n * TRAVEL, -n, seed)
    qs = [q_up]
    for h in np.arange(APPROACH, -OVERTRAVEL - 1e-9, -step):
        if qs[-1] is None:
            return None
        qs.append(model.ik(p + n * h, -n, qs[-1]))
    return None if qs[-1] is None else qs


def avoid_singular(model, targets, n, q_start):
    """Check every pose of every touch (above it, the whole descent) for singularities (SIGMA_MIN) and joint
    limits (LIMIT_MARGIN). A point that fails is moved towards the centre in 10 % steps until it is clear."""
    c, seed, out = targets[0][1], q_start, []
    for name, p in targets:
        for frac in np.arange(0.0, 0.91, 0.1):
            pp = p + frac * (c - p)
            qs = _poses(model, pp, n, seed)
            if qs is None:
                continue
            m = [margins(model, q) for q in qs]
            sig = min(x[0] for x in m)
            lim, joint = min((x[1], x[2]) for x in m)
            if sig >= SIGMA_MIN and lim >= LIMIT_MARGIN:
                break
        else:
            sys.exit(f'{name}: no pose clear of singularities / joint limits between it and the centre')
        if frac > 0:
            name = f'{name} (moved {frac * 100:.0f} % to the centre: singularity/limit)'
        print(f'  {name}: Jacobian min singular value {sig:.3f} (>= {SIGMA_MIN}), closest joint limit: joint {joint} '
              f'{np.degrees(lim):.0f} deg away (>= {np.degrees(LIMIT_MARGIN):.0f})')
        out.append((name, pp))
        seed = qs[0]
    return out


def plan_touches(model, targets, n, q_start):
    """IK for every pose (travel, approach, descent line) and board collision checks."""
    seed, plan = q_start, []
    n_line = int(round((APPROACH + OVERTRAVEL) / STEP)) + 1
    for name, p in targets:
        q_up = model.ik(p + n * TRAVEL, -n, seed)
        q_app = None if q_up is None else model.ik(p + n * APPROACH, -n, q_up)
        line, ql = [], q_app
        while ql is not None and len(line) < n_line:
            ql = model.ik(p + n * (APPROACH - STEP * len(line)), -n, ql)
            if ql is not None:
                line.append(ql)
        if q_up is None or q_app is None or len(line) < n_line:
            sys.exit(f'No IK solution for the touch point {name} at {np.round(p, 3).tolist()}')
        plan.append((name, p, q_up, q_app, line))
        seed = q_up
    # where the arm starts: its tool tip projected onto the touch points' plane (lifts are measured from there)
    tip = model.tip_pose(q_start).translation
    q_prev, p_prev, out = q_start, tip - n * (n @ (tip - plan[0][1])), []
    for name, p, q_up, q_app, line in plan:
        via = _detour(model, q_prev, q_up, p_prev, p, n)
        if via is None or not model.path_clear(q_up, q_app):
            sys.exit(f'Moving to the touch point {name} would hit the board (model check), also over the board at '
                     f'{", ".join(f"{h*1e3:.0f}" for h in LIFTS)} mm. Move the arm higher (e.g. to the camera '
                     'master view) and start again.')
        if via:
            print(f'  {name}: the direct move would hit the board (model check): going over it instead '
                  f'({(n @ (model.tip_pose(via[0]).translation - p_prev))*1e3:.0f} mm above the board)')
        out.append((name, p, q_up, q_app, line, via))
        q_prev, p_prev = q_up, p
    return out


LIFTS = (0.15, 0.25, 0.35)   # m above the board: detour heights when a direct move between touch points would hit it


def _detour(model, q_from, q_to, p_from, p_to, n):
    """Joint poses to pass on the way q_from -> q_to: [] if the direct move is clear of the board, else straight up
    above p_from to the lowest LIFTS height whose route (up, across, down to q_to) is clear; None if none is."""
    if model.path_clear(q_from, q_to):
        return []
    for h in LIFTS:
        qa = model.ik(p_from + n * h, -n, q_from)
        qb = None if qa is None else model.ik(p_to + n * h, -n, qa)
        if qb is not None and all(model.path_clear(a, b) for a, b in ((q_from, qa), (qa, qb), (qb, q_to))):
            return [qa, qb]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--board', default=os.path.join(cal.PROJECT, 'board_calibration.yaml'))
    pen = ap.add_mutually_exclusive_group(required=True)
    pen.add_argument('--pen-length', type=float, help='nominal Hand TCP -> pen tip along TCP z [m]')
    pen.add_argument('--flange-length', type=float,
                     help=f'nominal flange -> pen tip [mm], e.g. 336.3; the model measures from the Hand TCP, '
                          f'so this uses pen length = flange length - {HAND_TCP_FROM_FLANGE*1e3:.1f} mm')
    ap.add_argument('--contact-force', type=float, default=1.0, help='force along the normal that counts as contact [N]')
    ap.add_argument('--stop-force', type=float, default=3.0, help='stop the descent above this force [N]')
    ap.add_argument('--reflex-force', type=float, default=10.0,
                    help="real robot: libfranka's collision reflex (second stopper) [N]")
    ap.add_argument('--speed', type=float, default=0.002, help='descent speed [m/s]; slower = smaller impact force')
    ap.add_argument('--joint-speed', type=float, default=0.15, help='fastest joint for the moves between points [rad/s]')
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--out', default=os.path.join(cal.PROJECT, 'tcp_calibration.yaml'))
    ap.add_argument('--yes', action='store_true', help='simulation only: do not ask before moving')
    ap.add_argument('--sim', action='store_true', help='run against sim/sim.launch.py (spring-model force)')
    ap.add_argument('--sim-true-pen-length', type=float, default=0.145, help='sim: the real pen length (unknown to the method)')
    ap.add_argument('--sim-board-z', type=float, default=-0.010, help='sim: the real board height (unknown to the method)')
    ap.add_argument('--ip', default='172.16.0.2')
    args = ap.parse_args()
    if not 0.001 <= args.speed <= 0.02:
        sys.exit('--speed is in m/s, between 0.001 and 0.02')
    if args.flange_length is not None:
        args.pen_length = args.flange_length / 1000.0 - HAND_TCP_FROM_FLANGE
        print(f'Pen: {args.flange_length:.1f} mm from the flange = {args.pen_length*1e3:.1f} mm from the Hand TCP')
    if not 0.02 <= args.pen_length <= 0.40:
        sys.exit(f'pen length {args.pen_length*1e3:.1f} mm from the Hand TCP is outside 20..400 mm: '
                 '--pen-length is in metres from the Hand TCP, --flange-length in mm from the flange')
    if not 0.2 <= args.contact_force < args.stop_force <= 10.0:
        sys.exit('need 0.2 <= --contact-force < --stop-force <= 10 N')
    if not args.stop_force + 2.0 <= args.reflex_force <= 30.0:
        sys.exit('--reflex-force must be at least 2 N above --stop-force and at most 30 N')
    if not args.sim and args.ip != 'fake':
        args.yes = False                                   # always ask on the real robot (not the ROS sim or the MuJoCo fake)

    corners, n, d = load_board(args.board)
    targets = touch_targets(corners)
    model = Model(args.pen_length, args.camera_side, corners)
    arm = (SimArm if args.sim else FrankaArm)(args, model)
    contacts, log, now = [], [], {'name': ''}

    def show(s, F):
        arm.publish(make_markers(targets, contacts, text=f'{now["name"]}: s = {s*1e3:5.1f} mm   F = {F:4.1f} N'))

    try:
        # a point with no IK, or near a singularity / joint limit (e.g. with a long pen), is moved towards the centre
        print('Singularity / joint-limit check of every pose (above the point, the whole descent):')
        targets = avoid_singular(model, targets, n, arm.q())
        plan = plan_touches(model, targets, n, arm.q())
        print(f'Touch points (base frame), pen along -normal {np.round(-n, 4).tolist()}:')
        for name, p, *_ in plan:
            print(f'  {name:9s} {np.round(p, 4).tolist()}')
        print(f'Descent from {APPROACH*1e3:.0f} mm above the camera plane at {args.speed*1e3:.1f} mm/s. '
              f'Contact = first point above {args.contact_force:.1f} N; stop above {args.stop_force:.1f} N '
              f'or {OVERTRAVEL*1e3:.0f} mm past the plane.' +
              ('' if args.sim else f' Robot reflex at {args.reflex_force:.0f} N.'))
        if not args.yes and input('Start? The arm will move. [y/N] ').strip().lower() != 'y':
            sys.exit('aborted, the arm did not move')
        arm.publish(make_markers(targets, contacts))

        for name, p, q_up, q_app, line, via in plan:
            now['name'] = name
            for q in via:                                        # over the board, if the direct move would hit it
                arm.move_joints(q, args.joint_speed)
            arm.move_joints(q_up, args.joint_speed)
            arm.move_joints(q_app, args.joint_speed / 3)
            tip0 = model.tip_pose(arm.q()).translation
            s, F = arm.descend(line, n, args.speed, args.stop_force, APPROACH + OVERTRAVEL, show)
            base = in_air_force(s, F)
            hit = find_contact(s, F - base, args.contact_force)
            arm.move_joints(q_app, args.joint_speed / 3)         # back up first, then judge
            if hit is None or np.max(F - base) <= args.stop_force:     # did not stop on force
                arm.move_joints(q_up, args.joint_speed / 3)
                sys.exit(f'{name}: no contact within {OVERTRAVEL*1e3:.0f} mm past the camera plane. '
                         'Is the pen in the gripper, the board where the camera said, --pen-length right?')
            s0, i = hit
            c = tip0 - n * s0
            contacts.append(c)
            f_peak = float(np.max(F - base))
            log.append((name, c, s0, base, s[-1], f_peak))
            arm.publish(make_markers(targets, contacts))
            print(f'  {name:9s} contact at {np.round(c, 4).tolist()}  ({(n @ c + d)*1e3:+.2f} mm from the camera plane; '
                  f'arm went {(s.max()-s0)*1e3:.1f} mm further, peak {f_peak:.1f} N; in-air force {base:.2f} N)')
            arm.move_joints(q_up, args.joint_speed / 3)

        C = np.array(contacts)
        nt, dt = fit_plane(C, n)
        res = C @ nt + dt
        tilt = np.degrees(np.arccos(np.clip(nt @ n, -1, 1)))
        L_est = args.pen_length + (n @ C[0] + d)
        corners_t = corners - np.outer(corners @ nt + dt, nt)
        edges = cal.board_edges(corners_t)

        print('\n================ TCP calibration done ================')
        print(f'Touched plane (for the NOMINAL pen tip, pen length {args.pen_length*1e3:.1f} mm):')
        print(f'  {nt[0]:+.6f} x {nt[1]:+.6f} y {nt[2]:+.6f} z {dt:+.6f} = 0')
        print(f'  RMS residual of the 5 contacts: {np.sqrt(np.mean(res**2))*1e3:.2f} mm, '
              f'angle to the camera plane: {tilt:.3f} deg')
        print(f'Pen length estimate: {L_est*1e3:.1f} mm  (nominal {args.pen_length*1e3:.1f} mm; '
              'only as good as the camera plane height)')
        print(f'  = {(L_est + HAND_TCP_FROM_FLANGE)*1e3:.1f} mm from the flange  '
              f'(nominal {(args.pen_length + HAND_TCP_FROM_FLANGE)*1e3:.1f} mm)')
        print('\n================ BOARD (touched plane, base frame, metres) ================')
        for i, p in zip(cal.MARKER_IDS, corners_t):
            print(f'  P{i} = [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}]')
        for e in edges:
            v, u = e['vector'], e['direction']
            print(f'  P{e["from"]} -> P{e["to"]}:  length {e["length"]:.4f}   vector [{v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f}]'
                  f'   direction [{u[0]:+.4f}, {u[1]:+.4f}, {u[2]:+.4f}]')
        print(f'  Normal: [{nt[0]:+.6f}, {nt[1]:+.6f}, {nt[2]:+.6f}]')
        if args.sim:
            z_ok = args.sim_board_z - (args.pen_length - args.sim_true_pen_length)
            print(f'\nsim truth: pen {args.sim_true_pen_length*1e3:.1f} mm, board flat at z = {args.sim_board_z*1e3:.1f} mm')
            print(f'  touched plane vs truth: {np.degrees(np.arccos(np.clip(nt[2], -1, 1))):.3f} deg')
            print(f'  nominal-tip contacts should be at z = {z_ok*1e3:.2f} mm, got: '
                  + ', '.join(f'{c[2]*1e3:.2f}' for c in C))

        size = (np.linalg.norm(corners_t[1] - corners_t[0]) + 0.1, np.linalg.norm(corners_t[3] - corners_t[0]) + 0.1)
        arm.publish(make_markers(targets, contacts, (nt, corners_t.mean(axis=0), size),
                                 f'pen ~{L_est*1e3:.1f} mm, plane {tilt:.2f} deg from camera plane'))

        import yaml
        out = {
            'pen_length_nominal': args.pen_length,
            'pen_length_estimate': float(L_est),
            'frame': 'pen lengths from the Franka Hand TCP (flange + 0.1034 m along z)',
            'flange_length_nominal': float(args.pen_length + HAND_TCP_FROM_FLANGE),
            'flange_length_estimate': float(L_est + HAND_TCP_FROM_FLANGE),
            'touched_plane': {'n': nt.tolist(), 'd': float(dt), 'equation': 'n . p + d = 0',
                              'note': 'for the nominal pen tip; drawing with the nominal TCP on this plane is right'},
            'board': {'frame': 'robot base, metres',
                      'corners': {int(i): p.tolist() for i, p in zip(cal.MARKER_IDS, corners_t)},
                      'edges': [{'from': int(e['from']), 'to': int(e['to']), 'length': e['length'],
                                 'vector': e['vector'].tolist(), 'direction': e['direction'].tolist()} for e in edges],
                      'normal': nt.tolist()},
            'contacts': [{'point': name, 'position': c.tolist(), 'from_camera_plane_mm': float((n @ c + d) * 1e3),
                          'in_air_force_N': base, 'peak_force_N': float(fs)}
                         for name, c, s0, base, s_end, fs in log],
            'residuals_mm': (res * 1e3).tolist(),
            'angle_to_camera_plane_deg': float(tilt),
            'settings': {'contact_force_N': args.contact_force, 'stop_force_N': args.stop_force,
                         'speed_m_s': args.speed, 'sim': args.sim},
            'stamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        with open(args.out, 'w') as f:
            yaml.safe_dump(out, f, sort_keys=False)
        print(f'\nSaved {args.out}')
        time.sleep(0.5)
    finally:
        arm.close()


if __name__ == '__main__':
    main()
