"""Look at the robot + tool model (kinematic: no physics, the arm is posed by IK).

    python view_model.py [--calib CALIB]

    SPACE  open / close the gripper (duster hidden while open)
    ENTER  pad flat on the board  <->  6 cm above it
    Ctrl+right-drag etc.: normal MuJoCo viewer controls. Close the window to quit.
Prints the clearance of every tool part above the board when the pad is down.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import config as C
from board import Board
from sim_robot import FINGER_QPOS, build_model, init_data

Q_ABOVE_BOARD = [-0.3963, 0.0976, -0.4581, -2.2466, 0.056, 2.337, -0.1046]
TOOL_GEOMS = ["left_attachment", "right_attachment", "duster_mesh", "camera_mount", "d435"]


def ik(m, d, site, p_des, R_des, iters=300):
    """Damped least squares on the arm joints only (pose the model, not a controller)."""
    sid = m.site(site).id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    q, er = np.zeros(4), np.zeros(3)
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        mujoco.mju_mat2Quat(q, (R_des @ d.site_xmat[sid].reshape(3, 3).T).ravel())
        mujoco.mju_quat2Vel(er, q, 1.0)
        e = np.r_[p_des - d.site_xpos[sid], er]
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        d.qpos[:7] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
    mujoco.mj_forward(m, d)


def clearance(m, d, board):
    """Lowest point of each tool part above the board (mm)."""
    out = {}
    for name in TOOL_GEOMS:
        g = m.geom(name)
        R = d.geom_xmat[g.id].reshape(3, 3)
        if g.type[0] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_vertadr[g.dataid[0]], m.mesh_vertnum[g.dataid[0]]
            pts = d.geom_xpos[g.id] + m.mesh_vert[a:a + n] @ R.T
        else:                                                 # box corners
            s = m.geom_size[g.id]
            pts = np.array([d.geom_xpos[g.id] + R @ (s * [i, j, k])
                            for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        out[name] = 1000 * min(board.height(p) for p in pts)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default=str(C.SIM_BOARD_YAML))
    a = p.parse_args()
    board = Board.load(a.calib)
    m = build_model(board)
    d = mujoco.MjData(m)
    init_data(m, d, Q_ABOVE_BOARD)
    R_down = board.tool_rotation(np.diag([1.0, -1, -1]))
    centre = (np.mean(C.WIPE_U), np.mean(C.WIPE_V))
    st = {"open": False, "h": 0.0}

    def pose():
        ik(m, d, "tcp", board.to_base(*centre, st["h"]), R_down)

    pose()
    print("pad on the board, lowest point of each part above it (mm):")
    for k, v in clearance(m, d, board).items():
        print(f"  {k:18s} {v:6.1f}")
    st["h"] = 0.06
    pose()

    def key(k):
        if k == 32:                                           # space
            st["open"] = not st["open"]
        elif k == 257:                                        # enter
            st["h"] = 0.0 if st["h"] else 0.06
            pose()

    duster = m.geom("duster_mesh").id
    g = C.GRIP_WIDTH / 2
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        v.cam.lookat[:] = d.site_xpos[m.site("tcp").id]
        v.cam.distance = 0.5
        while v.is_running():
            target = 0.02 if st["open"] else C.GRIP_WIDTH / 2
            g += np.clip(target - g, -0.0005, 0.0005)          # ~2.5 cm/s per finger
            d.qpos[FINGER_QPOS] = g
            m.geom_rgba[duster, 3] = 0.0 if g > C.GRIP_WIDTH / 2 + 0.002 else 1.0
            mujoco.mj_forward(m, d)
            v.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
