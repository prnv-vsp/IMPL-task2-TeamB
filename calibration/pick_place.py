#!/usr/bin/env python3
"""Pick up / put back the pen or the duster from beside the base, found by the ArUco marker on its top.

Markers (Yash's marker sheet, DICT_4X4_50): ID 4, 11 mm, on the pen cap's top face; ID 5, 16 mm, on
the duster handle's end face. That face is also the one the attachments' lip rests on, so the grasp
is: hand axis through the marker centre, lip at the marker plane, fingers closed on the cap/handle
(Timo's station.grasp_from_tool_marker, grasp 9 mm below the marker = hand TCP). There is no marker on
the stand: the pen goes back where its cap marker was, the last 9 cm into the stand compliant (the
stand's funnel guides the tip into the hole).

  1. look   the wrist D435 from --look-height (0.40 m) above the station: find the tool's marker
  2. look   again from --close-height (0.20 m) straight above it: an 11 mm marker's depth is ~4 mm
            off from 0.40 m, ~1 mm from 0.20 m
  3. pick   open, joint move to --approach (0.10 m) above the grasp, straight down (joint position
            mode, IK every 2 mm; stops above --stop-force), grasp at the tool's width, straight up
  4. place  the reverse at the pose it was picked from (station_state.yaml); the pen's last 9 cm into
            the stand under Cartesian impedance, soft sideways (the funnel centres it); open only if it
            got there, straight up

    python3 pick_place.py --ip 172.16.0.2 pick pen          # real robot: asks before moving
    python3 pick_place.py --ip 172.16.0.2 place pen
MuJoCo (both tools beside the base, empty hand):
    PYTHONPATH=$PWD/tests/mujoco_fake:$PYTHONPATH FAKE_FRANKA_TOOL=station FAKE_FRANKA_VIEW=1 \\
        python3 pick_place.py --ip fake --yes demo         # pick + place the pen, then the duster
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pinocchio as pin
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'impedance_sim'))
import config as C                                     # noqa: E402

LIP = C.PEN_CAP_END_FROM_FLANGE                        # tool top face below the flange, when held
GRASP_BELOW_MARKER = C.HAND_TCP_FROM_FLANGE - LIP      # 9 mm: hand TCP below the marker plane
TOOLS = {   # marker id, marker size, gripper width, length below the hand TCP when held
    'pen': (C.PEN_MARKER_ID, C.PEN_MARKER_SIZE, C.PEN_GRIP_WIDTH, C.PEN_TIP_BELOW_TCP),
    'duster': (C.DUSTER_MARKER_ID, C.DUSTER_MARKER_SIZE, C.GRIP_WIDTH, C.DUSTER_PAD_BELOW_TCP),
}
STATE = HERE / 'station_state.yaml'


# ----------------------------------------------------------------------------- vision
def find_marker(images, K, dist, marker_id, size):
    """Median marker pose (camera frame, 4x4) over the images it was found in, or None."""
    par = cv2.aruco.DetectorParameters()
    par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), par)
    s = size / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])      # TL, TR, BR, BL
    ts, Rs = [], []
    for img in images:
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            if i == marker_id:
                ok, rv, tv = cv2.solvePnP(obj, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    ts.append(tv.ravel())
                    Rs.append(cv2.Rodrigues(rv)[0])
    if len(ts) < max(1, len(images) // 2):
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rs[len(Rs) // 2], np.median(ts, axis=0)
    return T


def grasp_from_marker(T_base_marker):
    """Hand TCP grasp point and the hand's z axis (into the tool) from the marker on the tool's top.
    Only the marker's position is used: the tools stand upright on the table, so the hand comes
    straight down. The normal solvePnP gives for an 11 mm marker is off by several degrees (5 deg
    in the sim), enough to tilt the pen by 14 mm at its tip and miss the stand's hole."""
    if T_base_marker[2, 2] < 0.7:
        raise SystemExit('The tool marker does not face up (tilted more than 45 deg): is the tool upright?')
    up = np.array([0.0, 0.0, 1.0])
    return T_base_marker[:3, 3] - up * GRASP_BELOW_MARKER, -up


# ----------------------------------------------------------------------------- robot
class Station:
    def __init__(self, a):
        import tcp_calibration as tc
        self.a = a
        self.model = tc.Model(0.001, a.camera_side)       # IK for the hand TCP (+1 mm)
        self.r = self.model.r
        self.arm = tc.FrankaArm(a, self.model)
        import pylibfranka
        self.gripper = pylibfranka.Gripper(a.ip)
        if a.ip == 'fake':
            import occ_map
            self.cam = occ_map.SimD435(self.arm.robot.w)
        else:
            import occ_map
            self.cam = occ_map.RealSense(self.model)

    def close(self):
        self.cam.close()

    def camera_ik(self, p, seed):
        """Joint angles with the camera at p looking straight down (image x along base -y)."""
        Rd = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
        q = np.array(seed, float)
        for _ in range(500):
            pin.framesForwardKinematics(self.r.model, self.r.data, self.r.full_q(q))
            T = self.r.data.oMf[self.r.cam]
            e = np.r_[p - T.translation, pin.log3(Rd @ T.rotation.T)]
            if np.linalg.norm(e) < 1e-6:
                break
            J = pin.computeFrameJacobian(self.r.model, self.r.data, self.r.full_q(q), self.r.cam,
                                         pin.LOCAL_WORLD_ALIGNED)[:, self.r.arm_idx]
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), self.r.lo, self.r.hi)
        if np.linalg.norm(e) > 1e-4:
            raise SystemExit(f'The camera cannot reach {np.round(p, 3).tolist()} looking down')
        return q

    def tcp_ik(self, p, z, seed):
        q = self.model.ik(p + z * 0.001, z, seed)          # the model's "tip" is 1 mm below the hand TCP
        if q is None:
            raise SystemExit(f'No IK solution for the hand at {np.round(p, 3).tolist()}')
        return q

    def look(self, marker, centre_xy, height):
        """Camera `height` above centre_xy (table level), pose of marker (id, size) in the base frame or None.
        Every tool marker in the same images is kept in self.seen {tool: base pose}."""
        mid, size = marker
        self.arm.move_joints(self.camera_ik(np.array([*centre_xy, self.a.table_z + height]), self.arm.q()),
                             self.a.joint_speed)
        images = [self.cam.read()[0] for _ in range(self.a.frames)]
        T_bc = self.r.fk(self.arm.q())[1].homogeneous
        self.seen = {}
        for t, (i, sz, _, _) in TOOLS.items():
            T = find_marker(images, self.cam.K, self.cam.dist, i, sz)
            if T is not None:
                self.seen[t] = T_bc @ T
        T_marker = find_marker(images, self.cam.K, self.cam.dist, mid, size)
        return None if T_marker is None else T_bc @ T_marker

    def tcp_ik_yaw(self, p, z, finger_dir, seed):
        """Hand TCP at p, hand z along z, the fingers opening along finger_dir (hand y)."""
        y = finger_dir - (finger_dir @ z) * z
        y /= np.linalg.norm(y)
        Rd = np.column_stack([np.cross(y, z), y, z])
        m, q = self.model, np.array(seed, float)
        for _ in range(500):
            T = m.tip_pose(q)
            e = np.r_[p + z * 0.001 - T.translation, pin.log3(Rd @ T.rotation.T)]
            if np.linalg.norm(e) < 1e-6:
                break
            J = pin.computeFrameJacobian(m.r.model, m.r.data, m.r.full_q(q), m.tip, pin.LOCAL_WORLD_ALIGNED)[:, m.r.arm_idx]
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), m.r.lo, m.r.hi)
        if np.linalg.norm(e) > 1e-4:
            raise SystemExit(f'No IK solution for the hand at {np.round(p, 3).tolist()} with that yaw')
        return q

    def locate(self, what, marker, station_xy):
        """Overview from --look-height, then a close look from --close-height above the marker."""
        T = self.look(marker, station_xy, self.a.look_height)
        if T is None:
            raise SystemExit(f'{what}: marker {marker[0]} not in view from {self.a.look_height} m above '
                             f'{np.round(station_xy, 3).tolist()} (--station)')
        overview = dict(self.seen)
        T2 = self.look(marker, T[:2, 3], self.a.close_height + T[2, 3] - self.a.table_z)
        self.seen = overview                                  # what the overview saw: the other tool too
        if T2 is None:
            raise SystemExit(f'{what}: marker lost in the close look')
        print(f'{what}: marker {marker[0]} at {np.round(T2[:3, 3], 4).tolist()} m '
              f'(overview said {np.round(T[:3, 3], 4).tolist()})')
        return T2

    def compliant(self, p1, z, stop_force, what):
        """Straight to p1 along the hand axis z under the FR3's Cartesian impedance, soft along the
        board (--insert-stiffness), stiff along z and in rotation. Used where a tool is in the pen stand:
        the V of the gripper holds the pen in line with the hand (4 lines of contact, it cannot tilt), so
        a pen leaning in the stand (cap up to ~7 mm off the hole) must move the HAND, not be forced
        straight; going in, the stand's funnel pushes the tip into the hole. Returns (distance left
        along z [m], sideways offset from p1 [m])."""
        r = self.arm.robot
        r.set_cartesian_impedance([self.a.insert_stiffness] * 2 + [1000.0] + [150.0] * 3)
        try:
            T = np.array(r.read_once().O_T_EE).reshape(4, 4, order='F')
            dist = float((p1 - T[:3, 3]) @ z)
            brake = self.a.speed * 0.2 / 2                          # tcp_calibration.descend's brake ramp
            n = -z if dist > 0 else z                               # descend() moves along -n
            self.arm.descend(None, n, self.a.speed, stop_force, max(abs(dist) - brake, 0.0), lambda *_: None)
        finally:
            r.set_cartesian_impedance([1000.0] * 3 + [150.0] * 3)   # FrankaArm's default again
        T = np.array(r.read_once().O_T_EE).reshape(4, 4, order='F')
        e = T[:3, 3] - p1
        side = float(np.linalg.norm(e - (e @ z) * z))
        print(f'  {what}: the hand moved {side * 1e3:.1f} mm sideways')
        return float(-(e @ z)) if dist > 0 else float(e @ z), side

    def line(self, p1, z, stop_force, what):
        """Hand TCP in a straight line from where it is to p1, hand axis z: joint position mode
        (the FR3's joint impedance, IK every 2 mm, minimum-jerk timing). Brakes within 0.2 s if the
        external force changes by more than stop_force. Returns the distance left to p1 [m]."""
        T0 = self.model.tip_pose(self.arm.q())
        p0 = T0.translation - T0.rotation[:, 2] * 0.001
        d = float(np.linalg.norm(p1 - p0))
        n = max(2, int(np.ceil(d / 0.002)) + 1)
        qs = [self.arm.q()]
        for k in range(1, n):
            qs.append(self.tcp_ik(p0 + (p1 - p0) * k / (n - 1), z, qs[-1]))
        qs = np.array(qs)
        T, BRAKE = max(1.0, 1.875 * d / self.a.speed), 0.2
        st = {'stop': None}

        def u_of(t):                                       # progress 0..1, braking after a stop
            if st['stop'] is None:
                x = min(t / T, 1.0)
                return 10 * x**3 - 15 * x**4 + 6 * x**5
            ts, us, vs = st['stop']
            tau = min(t - ts, BRAKE)
            return min(us + vs * (tau - tau**2 / (2 * BRAKE)), 1.0)

        def step(state, t):
            F = np.array(state.O_F_ext_hat_K[:3])
            if 'F0' not in st:
                st['F0'], qs[0] = F, np.array(state.q_d)
            if st['stop'] is None and np.linalg.norm(F - st['F0']) > stop_force:
                x = min(t / T, 1.0)
                st['stop'] = (t, u_of(t), (30 * x**2 - 60 * x**3 + 30 * x**4) / T)
                st['F'] = float(np.linalg.norm(F - st['F0']))
            u = u_of(t)
            i = min(int(u * (n - 1)), n - 2)
            q = qs[i] + (u * (n - 1) - i) * (qs[i + 1] - qs[i])
            cmd = self.arm.fr.JointPositions(list(q))
            cmd.motion_finished = (u >= 1.0 and st['stop'] is None and t >= T) or \
                (st['stop'] is not None and t - st['stop'][0] >= BRAKE)
            return cmd
        self.arm._run(lambda: self.arm.robot.start_joint_position_control(self.arm.fr.ControllerMode.JointImpedance),
                      step)
        Tn = self.model.tip_pose(self.arm.q())
        left = float(np.linalg.norm(p1 - (Tn.translation - Tn.rotation[:, 2] * 0.001)))
        if st['stop'] is not None:
            print(f'  {what}: stopped at {st["F"]:.1f} N, {left * 1e3:.0f} mm short')
        return left

    def pick(self, tool):
        mid, size, width, _ = TOOLS[tool]
        p, z = grasp_from_marker(self.locate(tool, TOOLS[tool][:2], self.a.station))
        self.gripper.move(C.OPEN_WIDTH, 0.05)
        other = self.seen.get('pen' if tool == 'duster' else 'duster')
        if tool == 'duster' and other is not None:
            # fingers opening at 90 deg to the line to the pen: they never swing towards it
            v = (other[:3, 3] - p) * [1, 1, 0]
            fingers = np.cross([0, 0, 1.0], v / np.linalg.norm(v))
            q_pre = self.tcp_ik_yaw(p - z * self.a.approach, z, fingers, self.arm.q())
            print(f'duster: fingers open across the line to the pen (pen {np.linalg.norm(v) * 1e3:.0f} mm away)')
        else:
            q_pre = self.tcp_ik(p - z * self.a.approach, z, self.arm.q())
        self.arm.move_joints(q_pre, self.a.joint_speed)
        if self.line(p, z, self.a.stop_force, 'down onto the tool') > 0.003:
            self.line(p - z * self.a.approach, z, 30.0, 'back up')
            raise SystemExit(f'{tool}: something is in the way above the tool (force stop); not grasping')
        if not self.gripper.grasp(width, 0.02, C.GRIP_FORCE, C.GRIP_EPSILON, C.GRIP_EPSILON):
            g = self.gripper.read_once()
            self.gripper.move(C.OPEN_WIDTH, 0.05)
            self.line(p - z * self.a.approach, z, 30.0, 'back up')
            raise SystemExit(f'{tool}: grasp failed (fingers at {g.width * 1e3:.1f} mm, expected {width * 1e3:.1f})')
        seat = p
        if tool == 'pen':           # out of the stand with the hand free to move onto the pen's axis (compliant())
            self.compliant(p - z * self.a.insert, z, self.a.lift_force, 'out of the stand')
            T = np.array(self.arm.robot.read_once().O_T_EE).reshape(4, 4, order='F')
            seat = T[:3, 3] + z * ((p - T[:3, 3]) @ z)      # the pen's axis (hand) at the grasp height:
        self.line(seat - z * self.a.lift, z, self.a.lift_force, 'up with the tool')   # where it goes back
        save_state(tool, seat, z)
        print(f'{tool}: picked (marker at {np.round(p, 4).tolist()}, the tool stood at {np.round(seat, 4).tolist()})')

    def place(self, tool):
        st = load_state().get(tool)
        if st is None:
            raise SystemExit(f'{tool}: no pick recorded in {STATE}, nowhere to put it back')
        p, z = np.array(st['grasp']), np.array(st['axis'])                 # where its marker was at the pick
        p_drop = p - z * self.a.drop                                       # let go just above the seat
        self.arm.move_joints(self.tcp_ik(p_drop - z * self.a.lift, z, self.arm.q()), self.a.joint_speed)
        if tool == 'pen':                    # position mode until the tip is just above the stand's funnel,
            self.line(p_drop - z * self.a.insert, z, self.a.place_force, 'down to the stand')
            left = self.compliant(p_drop, z, self.a.place_force, 'into the stand')[0]   # the funnel guides it
        else:
            left = self.line(p_drop, z, self.a.place_force, 'down to the seat')
        if left > 0.005:
            self.line(p_drop - z * self.a.lift, z, 30.0, 'back up')
            raise SystemExit(f'{tool}: did not reach its seat ({left * 1e3:.0f} mm short); still holding it')
        self.gripper.move(C.OPEN_WIDTH, 0.05)
        self.line(p_drop - z * self.a.approach, z, 30.0, 'up')
        print(f'{tool}: put back')


def load_state():
    return yaml.safe_load(STATE.read_text()) if STATE.exists() else {}


def save_state(tool, p, z):
    s = load_state()
    s[tool] = {'grasp': [float(v) for v in p], 'axis': [float(v) for v in z]}
    STATE.write_text(yaml.safe_dump(s, sort_keys=False))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('pick', 'place', 'demo'))
    ap.add_argument('tool', nargs='?', choices=tuple(TOOLS))
    ap.add_argument('--station', type=float, nargs=2, metavar=('X', 'Y'),
                    default=np.mean([C.PEN_STAND_XY, C.DUSTER_XY], axis=0).tolist(),
                    help='middle of the tool area, base frame [m] (default: the sim station)')
    ap.add_argument('--table-z', type=float, default=-0.021, help='table top in the base frame [m]')
    ap.add_argument('--look-height', type=float, default=0.40, help='camera above the table for the overview [m]')
    ap.add_argument('--close-height', type=float, default=0.20, help='camera above the marker for the close look [m]')
    ap.add_argument('--approach', type=float, default=0.10, help='straight down this far onto the tool [m]')
    ap.add_argument('--lift', type=float, default=0.12, help='straight up this far with the tool [m]')
    ap.add_argument('--drop', type=float, default=0.002, help='let go this far above where it was picked [m]')
    ap.add_argument('--speed', type=float, default=0.02, help='straight moves [m/s]')
    ap.add_argument('--stop-force', type=float, default=5.0, help='stop going down onto a tool above this force [N]')
    ap.add_argument('--lift-force', type=float, default=20.0, help='stop lifting a tool out above this force [N]')
    ap.add_argument('--place-force', type=float, default=10.0, help='stop putting a tool down above this force [N]')
    ap.add_argument('--insert', type=float, default=0.09,
                    help='in / out of the stand this far compliant (pen tip 10 mm above the stand) [m]')
    ap.add_argument('--insert-stiffness', type=float, default=300.0,
                    help='in / out of the stand: Cartesian impedance along the board [N/m]')
    ap.add_argument('--joint-speed', type=float, default=0.3, help='fastest joint in the joint moves [rad/s]')
    ap.add_argument('--frames', type=int, default=5, help='images per look')
    ap.add_argument('--reflex-force', type=float, default=35.0)
    ap.add_argument('--camera-side', type=int, choices=(1, -1), default=1)
    ap.add_argument('--yes', action='store_true', help='MuJoCo fake only: do not ask before moving')
    ap.add_argument('--ip', default='172.16.0.2')
    a = ap.parse_args()
    if a.action != 'demo' and a.tool is None:
        ap.error('pick / place need the tool: pen or duster')
    if a.yes and a.ip != 'fake':
        sys.exit('--yes is only for the MuJoCo fake (--ip fake)')
    if not a.yes and input(f'{a.action} {a.tool or "pen + duster"}: the arm will move. Start? [y/N] ').strip().lower() != 'y':
        sys.exit('aborted')
    st = Station(a)
    try:
        if a.action == 'demo':
            for tool in ('pen', 'duster'):
                st.pick(tool)
                st.place(tool)
        else:
            getattr(st, a.action)(a.tool)
    finally:
        st.close()


if __name__ == '__main__':
    main()
